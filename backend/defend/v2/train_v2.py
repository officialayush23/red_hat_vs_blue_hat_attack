"""
FraudShield v2 -- one trainer for every tabular domain and model family,
every run fully logged (tracker.py) and registered (registry.py).

Usage (repo root, inside .venv):
  python backend/defend/v2/train_v2.py --domain paysim --feature-set no_balance_artifacts
  python backend/defend/v2/train_v2.py --domain ieee_cis --model xgboost
  python backend/defend/v2/train_v2.py --domain baf --all-models          # LightGBM, XGBoost, CatBoost, LogReg
  python backend/defend/v2/train_v2.py --all                              # every domain on disk, default plan
  python backend/defend/v2/train_v2.py --domain paysim --augment-rounds 2 # + red-team rounds 1..2 (paysim, ibm_aml, ieee_cis)

Every run:
  1. builds causal features (domains.py), splits by TIME with boundaries from real rows only,
  2. trains the chosen family with early stopping on validation PR-AUC (logreg: no rounds),
  3. records training curves, data manifest, feature stats, preview rows, hyperparameters, environment,
  4. calibrates on validation, evaluates once on the frozen test period (+ red-team probes if present),
  5. registers a version, diffs it against the champion, promotes or not, and links the run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domains  # noqa: E402
import registry  # noqa: E402
from common import (IsotonicCalibrator, fingerprint_index, full_report, masks_from_cutoffs,  # noqa: E402
                    segment_recall, threshold_at_fpr)
from tracker import Run, feature_stats, preview_rows  # noqa: E402

FAMILIES = ["lightgbm", "xgboost", "catboost", "logreg"]


def signed_log(a):
    """Module-level (picklable) log-compression for the logistic-regression baseline."""
    return np.sign(a) * np.log1p(np.abs(a))


# ------------------------------------------------------------- families
def fit_lightgbm(Xtr, ytr, Xva, yva, cats, params, args, run):
    import lightgbm as lgb
    p = dict(params, metric="average_precision", num_threads=args.threads)
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cats or "auto")
    dva = lgb.Dataset(Xva, yva, categorical_feature=cats or "auto", reference=dtr)
    hist = {}
    b = lgb.train(p, dtr, num_boost_round=args.max_rounds, valid_sets=[dtr, dva], valid_names=["train", "val"],
                  callbacks=[lgb.early_stopping(args.early_stop, verbose=False), lgb.log_evaluation(200),
                             lgb.record_evaluation(hist)])
    run.curves_bulk("PR-AUC (average precision)", "train", hist["train"]["average_precision"])
    run.curves_bulk("PR-AUC (average precision)", "val", hist["val"]["average_precision"])
    best = int(b.best_iteration or b.current_iteration())
    imp = b.feature_importance("gain")
    return (lambda X: b.predict(X, num_iteration=best)), best, dict(zip(Xtr.columns, imp)), \
        (lambda path: b.save_model(str(path), num_iteration=best)), p


def fit_xgboost(Xtr, ytr, Xva, yva, cats, params, args, run):
    import xgboost as xgb
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", learning_rate=0.05,
             max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.6, reg_lambda=2.0,
             max_bin=256, nthread=args.threads or -1, seed=42)
    for c in cats:
        Xtr, Xva = Xtr.copy(), Xva.copy()
        Xtr[c], Xva[c] = Xtr[c].astype("category"), Xva[c].astype("category")
    dtr = xgb.DMatrix(Xtr, ytr, enable_categorical=bool(cats))
    dva = xgb.DMatrix(Xva, yva, enable_categorical=bool(cats))
    ev = {}
    b = xgb.train(p, dtr, num_boost_round=args.max_rounds, evals=[(dtr, "train"), (dva, "val")],
                  early_stopping_rounds=args.early_stop, evals_result=ev, verbose_eval=200)
    run.curves_bulk("PR-AUC (average precision)", "train", ev["train"]["aucpr"])
    run.curves_bulk("PR-AUC (average precision)", "val", ev["val"]["aucpr"])
    best = int(b.best_iteration) + 1
    gain = b.get_score(importance_type="total_gain")

    def predict(X):
        X = X.copy()
        for c in cats:
            X[c] = X[c].astype("category")
        return b.predict(xgb.DMatrix(X, enable_categorical=bool(cats)), iteration_range=(0, best))
    return predict, best, gain, (lambda path: b.save_model(str(path))), p


def fit_catboost(Xtr, ytr, Xva, yva, cats, params, args, run):
    from catboost import CatBoostClassifier, Pool
    p = dict(iterations=args.max_rounds, learning_rate=0.06, depth=8, l2_leaf_reg=3.0, eval_metric="PRAUC",
             loss_function="Logloss", random_seed=42, od_type="Iter", od_wait=args.early_stop,
             thread_count=args.threads or -1, verbose=200, use_best_model=True)
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in cats:
        Xtr[c], Xva[c] = Xtr[c].fillna(-1).astype(int), Xva[c].fillna(-1).astype(int)
    m = CatBoostClassifier(**p)
    m.fit(Pool(Xtr, ytr, cat_features=cats or None), eval_set=Pool(Xva, yva, cat_features=cats or None))
    ev = m.get_evals_result()
    key = [k for k in ev["validation"] if k.startswith("PRAUC")][0]
    if "learn" in ev and key in ev["learn"]:
        run.curves_bulk("PR-AUC (average precision)", "train", ev["learn"][key])
    run.curves_bulk("PR-AUC (average precision)", "val", ev["validation"][key])
    best = int(m.get_best_iteration()) + 1

    def predict(X):
        X = X.copy()
        for c in cats:
            X[c] = X[c].fillna(-1).astype(int)
        return m.predict_proba(X)[:, 1]
    return predict, best, dict(zip(Xtr.columns, m.get_feature_importance())), \
        (lambda path: m.save_model(str(path))), p


def fit_logreg(Xtr, ytr, Xva, yva, cats, params, args, run):
    """Honest linear baseline: median-impute, log-compress heavy tails, standardize."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.metrics import average_precision_score
    p = dict(C=1.0, class_weight="balanced", max_iter=400, solver="lbfgs")
    n = min(len(Xtr), args.logreg_max_rows)
    idx = np.random.default_rng(42).choice(len(Xtr), n, replace=False) if n < len(Xtr) else np.arange(len(Xtr))
    best_ap, best_model = -1, None
    for i, C in enumerate([0.01, 0.1, 1.0, 10.0]):
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), FunctionTransformer(signed_log), StandardScaler(),
                          LogisticRegression(**dict(p, C=C)))
        m.fit(Xtr.iloc[idx].astype(np.float64), ytr[idx])
        ap = average_precision_score(yva, m.predict_proba(Xva.astype(np.float64))[:, 1])
        run.curve("PR-AUC by regularisation C (val)", i + 1, ap, series=f"C sweep")
        print(f"   logreg C={C}: val PR-AUC {ap:.4f}")
        if ap > best_ap:
            best_ap, best_model, p["C"] = ap, m, C
    coef = np.abs(best_model[-1].coef_[0])
    p["rows_used"] = int(n)
    return (lambda X: best_model.predict_proba(X.astype(np.float64))[:, 1]), 1, dict(zip(Xtr.columns, coef)), \
        (lambda path: joblib.dump(best_model, path)), p


FIT = {"lightgbm": fit_lightgbm, "xgboost": fit_xgboost, "catboost": fit_catboost, "logreg": fit_logreg}
EXT = {"lightgbm": "lgbm.txt", "xgboost": "xgb.json", "catboost": "cbm", "logreg": "logreg.joblib"}


# --------------------------------------------------------------------- run
def run_one(dom: domains.DomainData, feature_set: str, family: str, args) -> dict:
    smoke = args.nrows is not None
    reg_domain = dom.name + ("__smoke" if smoke else "")
    cols = dom.feature_sets[feature_set]
    cats = [c for c in dom.categorical if c in cols]
    y = dom.feats["is_fraud"].to_numpy()
    tr, va, te, adv = masks_from_cutoffs(dom.time, *dom.cutoffs, dom.real_mask, dom.adv_mask)
    X = dom.feats[cols]
    n_syn = int((~dom.real_mask[tr]).sum())
    kind = "smoke" if smoke else "train"
    with Run(kind=kind, domain=reg_domain, name=f"{family} / {feature_set}", model_family=family,
             tags=[t for t in [dom.name, feature_set, f"rounds:{args.augment}" if args.augment is not None else None] if t]) as run:
        print(f"=== {dom.name} / {feature_set} / {family}: {len(cols)} features | train {len(tr):,} "
              f"({int(y[tr].sum()):,} fraud, {n_syn:,} synthetic) | val {len(va):,} | test {len(te):,} | probes {len(adv):,}")
        for s in dom.sources:
            run.data_source(**s)
        t = dom.time
        for name, idx in (("train", tr), ("val", va), ("test", te), ("red-team probes", adv)):
            if len(idx):
                run.split(name, int(len(idx)), int(y[idx].sum()), time_min=float(t[idx].min()), time_max=float(t[idx].max()),
                          synthetic_rows=int((~dom.real_mask[idx]).sum()))
        run.data_note(f"Time axis: {dom.time_axis}. Boundaries from real rows only: validation from {dom.cutoffs[0]:g}, "
                      f"test from {dom.cutoffs[1]:g}. Test rows are real rows only; red-team probe rows are scored separately.")
        sidx = tr if len(tr) <= 200_000 else np.random.default_rng(0).choice(tr, 200_000, replace=False)
        run.features(feature_stats(X.iloc[sidx], y[sidx]))
        run.preview("train", preview_rows(X.iloc[tr], y[tr], seed=1))
        run.preview("test", preview_rows(X.iloc[te], y[te], seed=2))
        if len(adv):
            run.preview("red-team probes", preview_rows(X.iloc[adv], y[adv], seed=3))
        if dom.raw_preview is not None:
            run.preview("raw input rows", dom.raw_preview)

        if len(va) == 0 or len(te) == 0 or y[va].sum() == 0 or y[te].sum() == 0:
            # RuntimeError, not SystemExit: the run must be logged as FAILED with this reason
            raise RuntimeError(f"split unusable: val {len(va):,} rows / {int(y[va].sum())} positives, "
                               f"test {len(te):,} rows / {int(y[te].sum())} positives -- the time range is too "
                               f"short (use more rows; --nrows now samples across the whole period)")
        base_params = domains.LGBM_PARAMS.get(dom.name, domains.LGBM_PARAMS["default"])
        t0 = time.time()
        predict, best, importance, save, used_params = FIT[family](
            X.iloc[tr], y[tr], X.iloc[va], y[va], cats, base_params, args, run)
        secs = time.time() - t0
        run.params(model_family=family, feature_set=feature_set, n_features=len(cols), categorical=cats,
                   best_iteration=best, max_rounds=args.max_rounds, early_stopping=args.early_stop,
                   **{f"hp.{k}": v for k, v in used_params.items()})

        s_va, s_te = predict(X.iloc[va]), predict(X.iloc[te])
        cal = IsotonicCalibrator().fit(s_va, y[va])
        report = full_report(s_te, y[te], s_va, y[va], test_calibrated=cal.transform(s_te))
        thr1 = threshold_at_fpr(s_va, y[va], 0.01)
        thr_op = threshold_at_fpr(s_va, y[va], 0.001)
        segments = segment_recall(s_te, y[te], dom.segments[te], thr_op)
        # per-segment recall and mean score on VALIDATION: what an adaptive red team may look at
        # (it must never choose its targets from the test set)
        val_seg = segment_recall(s_va, y[va], dom.segments[va], thr_op)
        for k_, v_ in val_seg.items():
            m_ = (np.asarray(dom.segments[va]) == k_) & (y[va] == 1)
            v_["mean_score"] = float(np.mean(s_va[m_])) if m_.any() else None
        run.set(val_segments=val_seg)
        # PR curve points (decimated) for the UI
        from sklearn.metrics import precision_recall_curve
        pr, rc, _ = precision_recall_curve(y[te], s_te)
        step = max(1, len(pr) // 200)
        run.set(pr_curve={"precision": pr[::step].tolist(), "recall": rc[::step].tolist()})

        try:
            from explain_misses import explain
            run.set(miss_analysis=[explain("test", s_te, y[te], thr_op, roc_auc=report["roc_auc"], n_val_pos=int(y[va].sum()),
                                           n_val_neg=int((y[va] == 0).sum()), threshold_from="validation, 0.1% false-alarm rate",
                                           segments=segments)])
        except Exception as e:
            run.data_note(f"miss analysis not computed: {e}")

        # episode replays (generated domains): every attack scenario in the TEST period as a chain of
        # steps with the blue team's score per step, plus a sample of genuine customers for contrast
        if getattr(dom, "events", None) is not None:
            try:
                from episodes import write_episodes
                n_ep = write_episodes(run, dom.events.iloc[te].reset_index(drop=True), s_te, thr_op)
                run.data_note(f"{n_ep} attack episodes from the test period saved for replay (Simulation tab)")
            except Exception as e:
                run.data_note(f"episodes not written: {e}")

        # population drift: did the inputs (and the model's scores) shift between the training
        # period and the test period? PSI > 0.25 = major shift, 0.1-0.25 = moderate.
        try:
            from graph_features import drift_report, psi
            dr = drift_report(X.iloc[tr], X.iloc[te])
            dr["score_psi_val_to_test"] = round(psi(s_va, s_te), 4)
            run.set(population_drift=dr)
            run.metrics(drift_score_psi=dr["score_psi_val_to_test"], drift_n_major_features=dr["n_major_shift"])
            top = ", ".join(f"{x['feature']} {x['psi']:.2f}" for x in dr["top"][:5])
            run.data_note(f"population drift train->test: {dr['n_major_shift']} features with major shift (PSI>0.25), "
                          f"{dr['n_moderate_shift']} moderate; score PSI val->test {dr['score_psi_val_to_test']}; top: {top}")
        except Exception as e:                    # drift monitoring must never break training
            run.data_note(f"population drift not computed: {e}")

        adversarial = None
        held_segs = {k: v for k, v in segments.items() if k.endswith("[held-out]")}
        if not len(adv) and held_segs:
            # generated domains (behaviour) keep held-out attack cells in the frozen TEST period
            # instead of a probe set: report them as the adversarial measure, so the promotion
            # rule's "adversarial gain" can reward a model that catches unseen variants
            n_h = sum(v["n_fraud"] for v in held_segs.values())
            adversarial = {"threshold": "fpr_0.1pct_on_val", "source": "held-out cells in the test period",
                           "n_probe_fraud_rows": int(n_h),
                           "recall_at_fpr_0.1pct": sum(v["recall"] * v["n_fraud"] for v in held_segs.values()) / n_h,
                           "recall_held_out_cells": sum(v["recall"] * v["n_fraud"] for v in held_segs.values()) / n_h,
                           "recall_train_cells": None,
                           "per_cell": {k: {"n": v["n_fraud"], "recall": v["recall"]} for k, v in held_segs.items()}}
            run.metrics(adversarial_recall=adversarial["recall_at_fpr_0.1pct"])
        if len(adv):
            import redteam
            rt = redteam.get(dom.name)
            s_adv, y_adv = predict(X.iloc[adv]), y[adv]
            cells = dom.adv_cells[adv]
            per_cell = {}
            for c in sorted(set(cells[y_adv == 1])):
                m = (cells == c) & (y_adv == 1)
                per_cell[c] = {"n": int(m.sum()), "recall": float((s_adv[m] >= thr_op).mean()),
                               "recall_at_fpr_1pct": float((s_adv[m] >= thr1).mean()), "mean_score": float(s_adv[m].mean())}
            held = [c for c in per_cell if c in rt.HELD_OUT]
            seen = [c for c in per_cell if c not in rt.HELD_OUT]

            def pooled(cs):
                n = sum(per_cell[c]["n"] for c in cs)
                return None if n == 0 else sum(per_cell[c]["recall"] * per_cell[c]["n"] for c in cs) / n
            adversarial = {"threshold": "fpr_0.1pct_on_val", "n_probe_fraud_rows": int(y_adv.sum()),
                           "recall_at_fpr_0.1pct": float((s_adv[y_adv == 1] >= thr_op).mean()),
                           "recall_at_fpr_1pct": float((s_adv[y_adv == 1] >= thr1).mean()),
                           "recall_held_out_cells": pooled(held), "recall_train_cells": pooled(seen), "per_cell": per_cell}

        op = report["operating_points"]
        run.metrics(pr_auc=report["pr_auc"], roc_auc=report["roc_auc"], brier=report["brier_calibrated"],
                    pr_auc_random=report["pr_auc_random_baseline"],
                    **{"recall_at_0.1pct_fpr": op["fpr_0.1pct_on_val"]["recall"],
                       "precision_at_0.1pct_fpr": op["fpr_0.1pct_on_val"]["precision"],
                       "recall_at_1pct_fpr": op["fpr_1pct_on_val"]["recall"]},
                    adversarial_recall=adversarial["recall_at_fpr_0.1pct"] if adversarial else None,
                    adversarial_held_out_recall=adversarial["recall_held_out_cells"] if adversarial else None,
                    train_seconds=round(secs, 1), operating_points=op, segments=segments,
                    segment_axis=dom.segment_axis, adversarial=adversarial)

        vid = registry.new_version_id(reg_domain)
        vdir = registry.version_dir(reg_domain)
        mpath = vdir / f"{vid}.{EXT[family]}"
        save(mpath)
        joblib.dump(cal, vdir / f"{vid}.calibrator.joblib")
        (vdir / f"{vid}.features.json").write_text(json.dumps({"columns": cols, "categorical": cats, "model_family": family,
                                                                 "threshold_fpr_1pct_raw": thr1, "threshold_fpr_0.1pct_raw": thr_op}, indent=2))
        run.artifact("model", mpath.relative_to(registry.MODELS_V2_DIR))
        top = sorted(((float(g), c) for c, g in importance.items()), reverse=True)[:20]
        run.set(top_features=[{"feature": c, "importance": g} for g, c in top])

        actions = []
        for s in dom.sources:
            if s.get("kind") == "synthetic_redteam":
                actions.append(f"added {s['train_rows']:,} red-team training rows from rounds 1..{s['rounds']} "
                               f"and scored {s['adv_probe_rows']:,} frozen probe rows separately")
        if args.note:
            actions.append(args.note)
        champ = registry.get_champion(reg_domain)
        if champ:
            if champ.get("model_family", "lightgbm") != family:
                actions.append(f"model family {champ.get('model_family', 'lightgbm')} -> {family}")
            if champ.get("feature_set") != feature_set:
                actions.append(f"feature set {champ.get('feature_set')} -> {feature_set}")
        for a in actions:
            run.change(a)
        if adversarial and len(adv) and not smoke and args.augment is not None:
            import redteam
            for a in redteam.get(dom.name).update_from_probe(adversarial["per_cell"]):
                run.change(a)

        version = {
            "version_id": vid, "domain": reg_domain, "dataset_domain": dom.name, "smoke": smoke, "run_id": run.id,
            "model_family": family, "feature_set": feature_set, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sources": dom.sources, "features": cols, "params": used_params,
            "n_train": int(len(tr)), "n_train_fraud": int(y[tr].sum()), "n_synthetic_train": n_syn,
            "n_val": int(len(va)), "best_iteration": best, "train_seconds": round(secs, 1),
            "test_fingerprint": fingerprint_index(te, y, dom.time), "time_cutoffs": list(dom.cutoffs),
            "test": report, "segment_axis": dom.segment_axis, "segments": segments, "adversarial": adversarial,
            "top_features": [{"feature": c, "gain": g} for g, c in top[:15]], "note": args.note or "",
            "artifacts": {"model": str(mpath.relative_to(registry.MODELS_V2_DIR))},
        }
        entry = registry.register(version, [c["text"] for c in run.rec["changes"]])
        run.outcome(vid, entry["decision"])
        print(f"[test] ROC-AUC {report['roc_auc']:.4f}  PR-AUC {report['pr_auc']:.4f} (random "
              f"{report['pr_auc_random_baseline']:.4f})  recall@0.1%FPR {op['fpr_0.1pct_on_val']['recall']:.4f}  "
              f"best_iter {best}  {secs:.0f}s")
        if adversarial:
            print(f"   red-team probes @0.1%FPR: recall {adversarial['recall_at_fpr_0.1pct']:.3f} "
                  f"(train cells {adversarial['recall_train_cells']}, held-out {adversarial['recall_held_out_cells']})")
        print(f"[registry] {vid}: {entry['decision']}")
        return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=sorted(domains.LOADERS))
    ap.add_argument("--feature-set", default=None, help="default: every feature set in domains.DEFAULT_PLAN")
    ap.add_argument("--model", choices=FAMILIES, default="lightgbm")
    ap.add_argument("--all-models", action="store_true", help="LightGBM, XGBoost, CatBoost and logistic regression")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--augment-rounds", type=int, default=None,
                    help="include the red-team probe set + training rounds 1..N (paysim, ibm_aml, ieee_cis)")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--max-rounds", type=int, default=5000)
    ap.add_argument("--early-stop", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--logreg-max-rows", type=int, default=1_000_000)
    ap.add_argument("--custom", default=None, help="custom dataset name for --domain custom_tx")
    for k in ("paysim", "ieee_txn", "ieee_id", "ulb", "baf", "elliptic", "ibm_aml"):
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, default=None)
    args = ap.parse_args()
    args.augment = args.augment_rounds

    names = [n for n in sorted(domains.LOADERS) if n != "custom_tx"] if args.all else ([args.domain] if args.domain else None)
    if not names:
        ap.error("give --domain or --all")
    families = FAMILIES if args.all_models else [args.model]
    for name in names:
        try:
            dom = domains.LOADERS[name](args)
        except FileNotFoundError as e:
            print(f"[skip] {name}: {e}")
            continue
        sets = [args.feature_set] if args.feature_set else domains.DEFAULT_PLAN[name]
        for fs in sets:
            for fam in families:
                run_one(dom, fs, fam, args)
        del dom


if __name__ == "__main__":
    main()
