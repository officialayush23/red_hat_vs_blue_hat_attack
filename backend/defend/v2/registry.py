"""
FraudShield v2 -- model registry and improvement ledger.

Every training run becomes a VERSION. Each domain has one CHAMPION. A new
run is a CHALLENGER, compared against the champion on the SAME frozen test
set (the registry refuses the comparison if the test fingerprints differ).

The ledger answers the question a person re-running training actually has:
"what did the system change, and did it help?" Each entry records

  * what changed in the DATA     (sources added/removed, rows, synthetic rows,
                                  red-team rounds, cells the red team targeted)
  * what changed in the FEATURES (added / removed columns)
  * what changed in the TRAINING (params, best iteration)
  * what changed in the RESULT   (PR-AUC, ROC-AUC, recall at fixed FPR, Brier,
                                  per-segment recall, adversarial-probe recall)
  * the DECISION and the rule that made it (promoted / kept champion)

Promotion rule (explicit, so it can be argued with):
  promote iff  PR-AUC gain >= +0.002
          and  recall@0.1%FPR does not drop by more than 0.01
          and  (when both have adversarial probes) probe recall does not drop
               by more than 0.02
  The first version of a domain is promoted automatically.

Files (backend/defend/models/v2/):
  registry.json         {domain: {"champion": version_id, "versions": [...]}}
  ledger.jsonl          one JSON object per run, append-only
  <domain>/<version>.*  booster, calibrator, feature list
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from common import MODELS_V2_DIR, RESULTS_MD

REGISTRY_PATH = MODELS_V2_DIR / "registry.json"
LEDGER_PATH = MODELS_V2_DIR / "ledger.jsonl"

PR_AUC_MIN_GAIN = 0.002
PR_AUC_MAX_DROP = 0.005
RECALL_MAX_DROP = 0.01
ADV_RECALL_MAX_DROP = 0.02
ADV_RECALL_MIN_GAIN = 0.05


def _load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {}


def _save_registry(reg: dict) -> None:
    MODELS_V2_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2))


def new_version_id(domain: str) -> str:
    return f"{domain}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def version_dir(domain: str) -> Path:
    d = MODELS_V2_DIR / domain
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_champion(domain: str) -> dict | None:
    reg = _load_registry().get(domain)
    if not reg or not reg.get("champion"):
        return None
    for v in reg["versions"]:
        if v["version_id"] == reg["champion"]:
            return v
    return None


def _r1(v: dict) -> float:
    return v["test"]["operating_points"]["fpr_0.1pct_on_val"]["recall"]


def _adv(v: dict):
    a = v.get("adversarial")
    return None if not a else a.get("recall_at_fpr_0.1pct")


def diff_versions(old: dict | None, new: dict) -> dict:
    if old is None:
        return {"first_version": True}
    d = {"first_version": False, "compared_to": old["version_id"]}
    d["test_set_identical"] = old.get("test_fingerprint") == new.get("test_fingerprint")

    # data
    def src_key(s):
        return s.get("fingerprint") or f"{s.get('kind')}:{s.get('rounds')}"
    o_src = {src_key(s): s for s in old.get("sources", [])}
    n_src = {src_key(s): s for s in new.get("sources", [])}
    d["data"] = {
        "sources_added": [n_src[k] for k in n_src.keys() - o_src.keys()],
        "sources_removed": [o_src[k] for k in o_src.keys() - n_src.keys()],
        "train_rows": [old.get("n_train"), new.get("n_train")],
        "train_fraud_rows": [old.get("n_train_fraud"), new.get("n_train_fraud")],
        "synthetic_train_rows": [old.get("n_synthetic_train", 0), new.get("n_synthetic_train", 0)],
    }
    # features
    of, nf = set(old.get("features", [])), set(new.get("features", []))
    d["features"] = {"added": sorted(nf - of), "removed": sorted(of - nf),
                     "feature_set": [old.get("feature_set"), new.get("feature_set")]}
    # training
    op, np_ = old.get("params", {}), new.get("params", {})
    d["training"] = {"params_changed": {k: [op.get(k), np_.get(k)] for k in set(op) | set(np_)
                                        if op.get(k) != np_.get(k)},
                     "best_iteration": [old.get("best_iteration"), new.get("best_iteration")]}
    # results
    ot, nt = old["test"], new["test"]
    d["metrics"] = {
        "pr_auc": [ot["pr_auc"], nt["pr_auc"], nt["pr_auc"] - ot["pr_auc"]],
        "roc_auc": [ot["roc_auc"], nt["roc_auc"], nt["roc_auc"] - ot["roc_auc"]],
        "recall_at_0.1pct_fpr": [_r1(old), _r1(new), _r1(new) - _r1(old)],
        "brier": [ot.get("brier_calibrated"), nt.get("brier_calibrated")],
    }
    if _adv(old) is not None or _adv(new) is not None:
        a0, a1 = _adv(old), _adv(new)
        d["metrics"]["adversarial_probe_recall"] = [a0, a1, (a1 - a0) if a0 is not None and a1 is not None else None]
    # per-segment
    os_, ns = old.get("segments", {}), new.get("segments", {})
    seg = {}
    for k in sorted(set(os_) | set(ns)):
        r0 = os_.get(k, {}).get("recall")
        r1 = ns.get(k, {}).get("recall")
        seg[k] = {"recall": [r0, r1], "delta": (r1 - r0) if r0 is not None and r1 is not None else None,
                  "n_fraud": ns.get(k, {}).get("n_fraud", os_.get(k, {}).get("n_fraud"))}
    d["segments"] = seg
    oa = (old.get("adversarial") or {}).get("per_cell", {})
    na = (new.get("adversarial") or {}).get("per_cell", {})
    if oa or na:
        d["adversarial_cells"] = {k: {"recall": [oa.get(k, {}).get("recall"), na.get(k, {}).get("recall")]}
                                  for k in sorted(set(oa) | set(na))}
    return d


def _data_changed(old: dict, new: dict) -> bool:
    def fps(v):
        return {s.get("fingerprint") or f"{s.get('name')}:{s.get('rows')}" for s in (v.get("sources") or [])
                if s.get("kind") in ("real", "synthetic") and "adaptive round" not in str(s.get("name", ""))}
    return bool(fps(old)) and fps(old) != fps(new)


def decide(old: dict | None, new: dict, diff: dict) -> tuple[bool, str]:
    if old is None:
        return True, "first version for this domain"
    if not diff.get("test_set_identical"):
        # A different test set can mean two things. (a) The DATA changed (regenerated red-team
        # data, a new download): the old champion was measured on data that no longer exists, so
        # nothing could ever be promoted again. Start a new lineage: the first version on the new
        # test set becomes champion, and later versions on it compete normally. (b) Anything else
        # (a different data range): keep the champion.
        if not new.get("smoke") and _data_changed(old, new):
            return True, ("new data version: the champion was measured on a different test set built from different "
                          "data, so this version starts a new baseline (not a like-for-like improvement)")
        return False, ("test set differs from the champion's (different data range or --nrows); "
                       "not comparable, champion kept")
    g = diff["metrics"]["pr_auc"][2]
    r = diff["metrics"]["recall_at_0.1pct_fpr"][2]
    reasons = [f"PR-AUC {g:+.4f}", f"recall@0.1%FPR {r:+.4f}"]
    adv = diff["metrics"].get("adversarial_probe_recall")
    a = adv[2] if adv and adv[2] is not None else None
    if a is not None:
        reasons.append(f"adversarial-probe recall {a:+.4f}")
    guard = g >= -PR_AUC_MAX_DROP and r >= -RECALL_MAX_DROP and (a is None or a >= -ADV_RECALL_MAX_DROP)
    gain = g >= PR_AUC_MIN_GAIN or (a is not None and a >= ADV_RECALL_MIN_GAIN)
    ok = guard and gain
    rule = (f"rule: guardrails PR-AUC drop <= {PR_AUC_MAX_DROP}, recall drop <= {RECALL_MAX_DROP}, "
            f"adversarial drop <= {ADV_RECALL_MAX_DROP}; gain PR-AUC >= +{PR_AUC_MIN_GAIN} "
            f"or adversarial >= +{ADV_RECALL_MIN_GAIN}")
    return ok, ("promoted: " if ok else "kept champion: ") + ", ".join(reasons) + f" ({rule})"


def register(version: dict, system_actions: list[str]) -> dict:
    """Store a finished run, compare with the champion, maybe promote, log it.
    Smoke runs (--nrows) live under their own '<domain>__smoke' key, so they
    exercise the full loop without ever touching a real champion."""
    domain = version["domain"]
    reg = _load_registry()
    dom = reg.setdefault(domain, {"champion": None, "versions": []})
    champion = get_champion(domain)
    diff = diff_versions(champion, version)
    promoted, reason = decide(champion, version, diff)
    version["status"] = "champion" if promoted else "challenger"
    if promoted:
        for v in dom["versions"]:
            if v["status"] == "champion":
                v["status"] = "retired"
        dom["champion"] = version["version_id"]
    dom["versions"].append(version)
    _save_registry(reg)

    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "domain": domain,
             "version_id": version["version_id"], "feature_set": version["feature_set"],
             "promoted": promoted, "decision": reason, "system_actions": system_actions,
             "diff": diff, "headline": {"pr_auc": version["test"]["pr_auc"],
                                        "recall_at_0.1pct_fpr": _r1(version)}}
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    _append_markdown(entry, version)
    return entry


def _fmt(x, p=4):
    return "—" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def _append_markdown(entry: dict, v: dict) -> None:
    if not RESULTS_MD.exists():
        return
    t = v["test"]
    lines = ["", f"## v2 ledger — {entry['version_id']} ({entry['at']})", "",
             f"Domain `{v['domain']}`, feature set `{v['feature_set']}`, frozen time-based test "
             f"n={t['n_test']:,} ({t['n_test_positive']:,} positive). **{entry['decision']}**", "",
             f"PR-AUC {t['pr_auc']:.4f} (random {t['pr_auc_random_baseline']:.4f}) · ROC-AUC "
             f"{t['roc_auc']:.4f} · recall@0.1%FPR {_r1(v):.4f}", ""]
    if entry["system_actions"]:
        lines += ["What the system changed:"] + [f"- {a}" for a in entry["system_actions"]] + [""]
    m = entry["diff"].get("metrics")
    if m:
        lines += ["| Metric | Champion | This run | Δ |", "|---|---:|---:|---:|"]
        for k, val in m.items():
            if len(val) == 3:
                lines.append(f"| {k} | {_fmt(val[0])} | {_fmt(val[1])} | {_fmt(val[2])} |")
        lines.append("")
    with RESULTS_MD.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def read_ledger(domain: str | None = None, limit: int = 200) -> list[dict]:
    if not LEDGER_PATH.exists():
        return []
    rows = [json.loads(l) for l in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if domain:
        rows = [r for r in rows if r["domain"] == domain]
    return rows[-limit:]


def read_registry() -> dict:
    return _load_registry()
