"""
FraudShield v2 -- phishing / scam text detector (SMS, email, chat), incl. Hinglish.

v1: TF-IDF + logistic regression on difraud; on our own generated set it caught
5 of 6 mutation cells 100% but the low-urgency, link-free `employer_hr` email only
36% (and those scored BELOW the average legitimate message), with a 39% FPR when
its validation threshold was transferred.

v2 trains and compares three families, every run logged and registered:
  tfidf_lr     word 1-2 grams + char 3-5 grams, logistic regression (v1-style, stronger features)
  minilm_lr    multilingual sentence embeddings (paraphrase-multilingual-MiniLM-L12-v2,
               covers Hindi/Hinglish) + logistic regression
  hybrid_lgbm  embeddings + interpretable scam cues (authority claim, urgency, secrecy,
               payment ask, link/number present) -> LightGBM

Data:
  difraud      difraud/difraud "phishing" + "sms" domains (real, labelled; train / validation / test)
  sms_spam     UCI SMS Spam Collection (training only, optional; spam is not always fraud)
  own          our generated phishing cases: train-portion cells may be trained on,
               held-out cells (incl. low-urgency employer_hr) are TEST only

Primary registered test set: own (our scam typologies) unless --primary difraud_test.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from media_common import EMB_CACHE, RAW, evaluate_sets, own_cases, register_media  # noqa: E402
import registry  # noqa: E402
from tracker import Run  # noqa: E402

HF_DIFRAUD = "https://huggingface.co/datasets/difraud/difraud/resolve/main"
ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CUES = {
    "authority": r"\b(bank|rbi|police|cbi|customs|income tax|kyc|hr|payroll|officer|court|government|sbi|hdfc|icici|paytm|upi)\b",
    "urgency": r"\b(urgent|immediately|now|today|within \d+|last chance|suspend|blocked|expire|turant|jaldi|abhi)\b",
    "secrecy": r"\b(do not share|don't tell|confidential|secret|kisi ko mat)\b",
    "payment": r"\b(pay|transfer|send|upi|otp|pin|refund|fee|deposit|amount|rs\.?|inr|₹|paise|bhejo)\b",
    "credential": r"\b(otp|password|pin|cvv|login|verify|confirm your|details|aadhaar|pan)\b",
    "link": r"(https?://|www\.|bit\.ly|tinyurl|\.xyz|\.top|\.link)",
    "phone": r"(\+?\d[\d\s-]{8,}\d)",
}


def cue_features(texts) -> pd.DataFrame:
    rows = []
    for t in texts:
        low = (t or "").lower()
        r = {f"cue_{k}": len(re.findall(p, low)) for k, p in CUES.items()}
        r["len_chars"] = len(low)
        r["frac_upper"] = sum(c.isupper() for c in (t or "")) / max(1, len(t or ""))
        r["n_exclaim"] = low.count("!")
        r["n_digits"] = sum(c.isdigit() for c in low)
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ data
def difraud(split: str) -> pd.DataFrame:
    rows = []
    for dom in ("phishing", "sms"):
        p = RAW / "difraud" / dom / f"{split}.jsonl"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(f"{HF_DIFRAUD}/{dom}/{split}.jsonl", p)
            except Exception as e:
                print(f"[difraud] could not download {dom}/{split}: {e}")
                continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"id": f"difraud:{dom}:{split}:{len(rows)}", "text": r["text"], "label": int(r["label"]),
                             "source": f"difraud/{dom}/{split}", "cell": f"difraud_{dom}"})
    return pd.DataFrame(rows)


def sms_spam() -> pd.DataFrame:
    hits = sorted((RAW / "sms_spam").rglob("*.csv"))
    if not hits:
        return pd.DataFrame()
    d = pd.read_csv(hits[0], encoding="latin-1")
    d = d.iloc[:, :2]
    d.columns = ["label", "text"]
    return pd.DataFrame({"id": [f"smsspam:{i}" for i in range(len(d))], "text": d["text"].astype(str),
                         "label": (d["label"] == "spam").astype(int), "source": "uci_sms_spam", "cell": "sms_spam"})


def own(with_redteam: bool = True) -> pd.DataFrame:
    """v1 generated cases + (when present) the v2 text red team's cells and hard negatives."""
    def text_of(c):
        return " ".join(x for x in (c.get("subject"), c.get("body")) if x)
    bp = lambda p: text_of(json.loads(p.read_text(encoding="utf-8")))  # noqa: E731
    parts = [own_cases("phishing_attacks", "phishing_bonafide", None, "*.json", bonafide_payload=bp)]
    if with_redteam:
        rt = own_cases("phishing_attacks_v2", "phishing_bonafide_v2", None, "*.json", bonafide_payload=bp)
        if len(rt):
            rt["source"] = rt["source"].str.replace("own:", "redteam_v2:")
            parts.append(rt)
    df = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    if not len(df):
        return df
    df["text"] = [text_of(m) if lab == 1 else pay for m, lab, pay in zip(df["meta"], df["label"], df["payload"])]
    return df.drop(columns=["meta", "payload"])


# -------------------------------------------------------------- encoders
def embed(texts, run, batch=64):
    import hashlib
    import torch
    from transformers import AutoModel, AutoTokenizer
    cache_p = EMB_CACHE / "text" / (ENCODER.replace("/", "__") + ".npz")
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_p.exists():
        z = np.load(cache_p)
        cache = dict(zip(z["ids"].tolist(), z["emb"]))
    keys = [hashlib.sha1(t.encode("utf-8", "ignore")).hexdigest() for t in texts]
    todo = sorted({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    if todo:
        tok = AutoTokenizer.from_pretrained(ENCODER)
        mdl = AutoModel.from_pretrained(ENCODER).eval()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mdl.to(dev)
        t0 = time.time()
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            enc = tok([t for _, t in chunk], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
            with torch.no_grad():
                h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy().astype(np.float16)
            for (k, _), v in zip(chunk, e):
                cache[k] = v
            if (i // batch) % 20 == 0:
                print(f"   embedded {min(i + batch, len(todo)):,}/{len(todo):,} texts ({time.time() - t0:.0f}s)")
        np.savez(cache_p, ids=np.array(list(cache)), emb=np.stack(list(cache.values())))
        run.change(f"embedded {len(todo):,} new texts with {ENCODER} (cached)")
    return np.stack([cache[k] for k in keys]).astype(np.float32)


# ------------------------------------------------------------------ fit
def fit(family, tr, va, run, args):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import FeatureUnion, make_pipeline
    if family == "tfidf_lr":
        best = (-1, None, None)
        for i, C in enumerate([0.5, 2.0, 8.0, 32.0]):
            m = make_pipeline(FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)),
                                            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000))]),
                              LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
            m.fit(tr["text"], tr["label"])
            ap = average_precision_score(va["label"], m.predict_proba(va["text"])[:, 1])
            run.curve("val PR-AUC by regularisation C", i + 1, ap, "val")
            print(f"   tfidf_lr C={C}: val PR-AUC {ap:.4f}")
            if ap > best[0]:
                best = (ap, m, C)
        run.params(**{"hp.C": best[2], "hp.word_ngrams": "1-2", "hp.char_ngrams": "3-5", "hp.class_weight": "balanced"})
        return (lambda d: best[1].predict_proba(d["text"])[:, 1]), best[1]
    E_tr, E_va = embed(list(tr["text"]), run), embed(list(va["text"]), run)
    if family == "minilm_lr":
        from sklearn.preprocessing import StandardScaler
        best = (-1, None, None)
        for i, C in enumerate([0.05, 0.2, 1.0, 5.0]):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
            m.fit(E_tr, tr["label"])
            ap = average_precision_score(va["label"], m.predict_proba(E_va)[:, 1])
            run.curve("val PR-AUC by regularisation C", i + 1, ap, "val")
            print(f"   minilm_lr C={C}: val PR-AUC {ap:.4f}")
            if ap > best[0]:
                best = (ap, m, C)
        run.params(**{"hp.encoder": ENCODER, "hp.C": best[2], "hp.class_weight": "balanced"})
        return (lambda d: best[1].predict_proba(embed(list(d["text"]), run))[:, 1]), best[1]
    # hybrid_lgbm
    import lightgbm as lgb

    def X(d, E):
        c = cue_features(d["text"])
        return np.hstack([E, c.to_numpy(dtype=np.float32)]), list(c.columns)
    Xtr, cue_cols = X(tr, E_tr)
    Xva, _ = X(va, E_va)
    hist = {}
    p = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=20, feature_fraction=0.5,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42, metric="average_precision")
    b = lgb.train(p, lgb.Dataset(Xtr, tr["label"]), 3000, valid_sets=[lgb.Dataset(Xtr, tr["label"]), lgb.Dataset(Xva, va["label"])],
                  valid_names=["train", "val"], callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(hist), lgb.log_evaluation(200)])
    run.curves_bulk("PR-AUC (average precision)", "train", hist["train"]["average_precision"])
    run.curves_bulk("PR-AUC (average precision)", "val", hist["val"]["average_precision"])
    run.params(**{f"hp.{k}": v for k, v in p.items()}, best_iteration=int(b.best_iteration), cue_features=cue_cols)
    imp = b.feature_importance("gain")
    names = [f"emb_{i}" for i in range(E_tr.shape[1])] + cue_cols
    run.set(top_features=[{"feature": n, "importance": float(g)} for g, n in sorted(zip(imp, names), reverse=True)[:20]])
    return (lambda d: b.predict(X(d, embed(list(d["text"]), run))[0], num_iteration=b.best_iteration)), b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf_lr", "minilm_lr", "hybrid_lgbm"], default="tfidf_lr")
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--no-own-train", action="store_true")
    ap.add_argument("--no-sms-spam", action="store_true")
    ap.add_argument("--no-redteam-text", action="store_true", help="exclude the v2 text red-team cells / hard negatives")
    ap.add_argument("--custom", default=None, help="use a custom dataset (data/custom/<name>) instead of the generated cases")
    ap.add_argument("--max-difraud", type=int, default=None, help="cap rows per difraud split (smoke tests)")
    ap.add_argument("--primary", default="own")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    fams = ["tfidf_lr", "minilm_lr", "hybrid_lgbm"] if args.all_models else [args.model]

    d_tr, d_va, d_te = difraud("train"), difraud("validation"), difraud("test")
    if args.max_difraud:
        d_tr, d_va, d_te = (d.sample(min(len(d), args.max_difraud), random_state=0) for d in (d_tr, d_va, d_te))
    spam = pd.DataFrame() if args.no_sms_spam else sms_spam()
    if args.custom:
        from media_common import custom_cases
        o = custom_cases(args.custom, "phishing_scam", "text").rename(columns={"payload": "text"}).drop(columns=["meta"])
    else:
        o = own(not args.no_redteam_text)
    held = set(o.loc[(o["portion"] == "held_out") & (o["label"] == 1), "cell"]) if len(o) else set()

    for fam in fams:
        with Run(kind="smoke" if args.smoke else "train", domain="text" + ("__smoke" if args.smoke else ""),
                 name=f"{fam} (phishing / scam text)", model_family=fam, tags=["phishing", "sms", "text"]) as run:
            parts_tr = [d_tr] + ([spam] if len(spam) else []) + ([o[o["split"] == "train"]] if len(o) and not args.no_own_train else [])
            tr = pd.concat(parts_tr, ignore_index=True)
            va = pd.concat([d_va] + ([o[o["split"] == "val"]] if len(o) else []), ignore_index=True)
            sources = []
            for name, d in (("difraud train", d_tr), ("difraud validation", d_va), ("difraud test", d_te), ("UCI SMS spam", spam), (f"custom dataset {args.custom}" if args.custom else "own generated", o)):
                if len(d):
                    sources.append({"kind": "own_generated" if name == "own generated" else "real", "name": name, "rows": int(len(d)),
                                    "fraud_rows": int(d["label"].sum()), "fingerprint": f"{name}:{len(d)}"})
                    run.data_source(**sources[-1])
            run.params(model_family=fam, own_train=not args.no_own_train, sms_spam=len(spam) > 0, primary=args.primary,
                       redteam_text=not args.no_redteam_text)
            if len(o) and not args.no_redteam_text and (o["source"].str.startswith("redteam_v2")).any():
                rtn = o[o["source"].str.startswith("redteam_v2")]
                run.change(f"added text red-team data: {int(rtn['label'].sum())} scams across urgency x link x channel x language "
                           f"cells and {int((rtn['label'] == 0).sum())} hard legitimate look-alikes (held-out targets excluded)")
            run.split("train", len(tr), int(tr["label"].sum()), by_source=tr.groupby("source")["label"].agg(["count", "sum"]).to_dict("index"))
            run.split("val", len(va), int(va["label"].sum()), by_source=va.groupby("source")["label"].agg(["count", "sum"]).to_dict("index"))
            tests = {"difraud_test": d_te}
            if len(o):
                tests["own"] = o[o["split"] == "test"]
                run.data_note("Own held-out cells (never trained on): " + ", ".join(sorted(held)))
            for k, d in tests.items():
                run.split(f"test: {k}", len(d), int(d["label"].sum()))
            for k, d in [("train", tr), ("val", va)] + [(f"test: {k}", v) for k, v in tests.items()]:
                run.samples(k, d.sample(min(len(d), 40), random_state=3)[["id", "label", "source", "cell", "text"]].to_dict("records"))
            if not args.no_own_train and len(o):
                run.change(f"trained on {int((o['split'] == 'train').sum()):,} of our own train-portion scam cases "
                           f"(held-out cells stay test-only)")

            predict, model = fit(fam, tr, va, run, args)
            sv = predict(va)
            src_val = {"difraud_test": va["source"].str.startswith("difraud"),
                       "own": ~va["source"].str.startswith("difraud")}
            sets = {}
            for k, d in tests.items():
                if not len(d):
                    continue
                m = src_val.get(k)
                sets[k] = {"scores": predict(d), "y": d["label"].to_numpy(), "segments": d["cell"].to_numpy(),
                           "cells": d["cell"].to_numpy() if k == "own" else None,
                           "val": (sv[m.to_numpy()], va["label"].to_numpy()[m.to_numpy()]) if m is not None else None,
                           "val_name": f"{k} validation slice"}
            run.change("thresholds calibrated per source: each test set uses the 1%-FPR threshold of its own validation slice")
            rep, per, adv = evaluate_sets(run, sets, sv, va["label"].to_numpy(), args.primary, held)
            reg_domain = "text" + ("__smoke" if args.smoke else "")
            path = registry.version_dir(reg_domain) / f"{run.id}.{fam}.joblib"
            try:
                joblib.dump(model, path)
                run.artifact("model", path)
            except Exception as e:
                run.note(f"model not saved: {e}")
            if args.note:
                run.change(args.note)
            register_media(run, "text", fam, fam, rep, per, adv, sources, len(tr), int(tr["label"].sum()),
                           dict(run.rec["params"]), list(tests[args.primary]["id"]) if args.primary in tests else [],
                           note=args.note, smoke=args.smoke)


if __name__ == "__main__":
    main()
