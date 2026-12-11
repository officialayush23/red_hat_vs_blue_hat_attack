"""
FraudShield v2 -- shared pieces for the media detectors (voice deepfake,
synthetic face, phishing / scam text, document tampering).

Same rules as the tabular domains:
  * score() never sees labels; thresholds are picked on VALIDATION only;
  * our own red-team cases keep their split_portion: "train" cases may be
    trained on, "held_out" cases (mutation combinations never trained on)
    are only ever scored;
  * every run is logged by tracker.Run and registered by registry.register,
    so Model Lab shows versions, the ledger and the improvement chart for
    media models exactly like for transaction models.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common import REPO_ROOT, full_report, threshold_at_fpr
import registry

GEN = REPO_ROOT / "data" / "generated"
RAW = REPO_ROOT / "data" / "raw"
EMB_CACHE = GEN / "embeddings_v2"


def stable_frac(key: str) -> float:
    """Deterministic 0..1 from a string (for hash-based splits)."""
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def cell_of(case: dict) -> str:
    mp = case.get("mutation_params") or {}
    return "|".join(f"{k}={mp[k]}" for k in sorted(mp)) or "unknown"


def own_cases(attack_dir: str, bonafide_dir: str, payload_key: str | None, bonafide_glob: str,
              bonafide_payload=None) -> pd.DataFrame:
    """Our own generated attacks + bonafide, one row per case.

    columns: id, label, portion (train|held_out|bonafide), cell, payload (path or text), source
    Bonafide items are split 70/15/15 by hash into train/val/test.
    """
    rows = []
    ad = GEN / attack_dir
    for p in sorted(ad.rglob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "case_id" not in c:
            continue
        payload = c.get(payload_key) if payload_key else None
        if payload_key and isinstance(payload, str) and ("\\" in payload or "/" in payload):
            cand = REPO_ROOT / payload.replace("\\", "/")
            if not cand.exists():
                cand = p.with_suffix(Path(payload.replace("\\", "/")).suffix)
            payload = str(cand)
        if payload is None:
            payload = str(p)
        rows.append({"id": c["case_id"], "label": 1, "portion": c.get("split_portion", "train"),
                     "cell": cell_of(c), "payload": payload, "source": f"own:{attack_dir}", "meta": c})
    bd = GEN / bonafide_dir
    for p in sorted(bd.glob(bonafide_glob)):
        if p.name.startswith("."):
            continue
        payload = bonafide_payload(p) if bonafide_payload else str(p)
        rows.append({"id": p.stem, "label": 0, "portion": "bonafide", "cell": "bonafide", "payload": payload,
                     "source": f"own:{bonafide_dir}", "meta": {}})
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    f = df["id"].map(stable_frac)
    split = np.where(df["portion"] == "held_out", "test",
                     np.where(df["portion"] == "bonafide", np.where(f < 0.7, "train", np.where(f < 0.85, "val", "test")),
                              np.where(f < 0.8, "train", "val")))
    df["split"] = split
    return df


def eer(scores, y) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def evaluate_sets(run, sets: dict, val_scores, y_val, primary: str, held_out_cells: set | None = None):
    """sets: {name: {"scores", "y", "segments" (optional), "cells" (optional)}}
    Thresholds from VAL (1% FPR and 0.1% FPR when val has enough negatives).
    Logs everything to the run and returns (primary_report, per_set_metrics, adversarial)."""
    y_val = np.asarray(y_val).astype(int)
    thr1_global = threshold_at_fpr(val_scores, y_val, 0.01)
    thr01 = threshold_at_fpr(val_scores, y_val, 0.001)
    out, primary_report, adversarial = {}, None, None
    from explain_misses import explain
    misses = []
    for name, s in sets.items():
        sc, y = np.asarray(s["scores"]), np.asarray(s["y"]).astype(int)
        # Per-source calibration: a test set may carry the validation slice from ITS OWN source
        # (e.g. own clones vs ASVspoof). Thresholds then come from that slice, never from test.
        sv, yv, cal_src = val_scores, y_val, "all validation"
        if s.get("val") is not None:
            vs, vy = np.asarray(s["val"][0]), np.asarray(s["val"][1]).astype(int)
            if vy.min() != vy.max() and (vy == 0).sum() >= 10:
                sv, yv, cal_src = vs, vy, s.get("val_name", "same-source validation")
        thr1 = threshold_at_fpr(sv, yv, 0.01)
        if y.min() == y.max():
            if y.sum():
                out[name] = {"n": int(len(y)), "n_pos": int(y.sum()), "note": "attacks only: recall at the validation threshold",
                             "recall_at_1pct_fpr": float((sc >= thr1).mean())}
                misses.append(explain(name, sc, y, thr1, n_val_pos=int(yv.sum()), n_val_neg=int((yv == 0).sum()),
                                      threshold_from=cal_src))
            else:
                out[name] = {"n": int(len(y)), "n_pos": 0, "note": "genuine only: false-alarm rate at the validation threshold",
                             "fpr_at_val_1pct_threshold": float((sc >= thr1).mean())}
            continue
        rep = full_report(sc, y, sv, yv)
        m = {"n": int(len(y)), "n_pos": int(y.sum()), "threshold_from": cal_src,
             "recall_at_global_val_threshold": float((sc[y == 1] >= thr1_global).mean()),
             "roc_auc": rep["roc_auc"], "pr_auc": rep["pr_auc"],
             "eer": eer(sc, y), "recall_at_1pct_fpr": rep["operating_points"]["fpr_1pct_on_val"]["recall"],
             "fpr_at_val_1pct_threshold": rep["operating_points"]["fpr_1pct_on_val"]["false_positive_rate"],
             "recall_at_0.1pct_fpr": rep["operating_points"]["fpr_0.1pct_on_val"]["recall"]}
        if s.get("segments") is not None:
            seg = np.asarray(s["segments"])
            m["segments"] = {str(v): {"n_fraud": int(((seg == v) & (y == 1)).sum()),
                                      "recall": float((sc[(seg == v) & (y == 1)] >= thr1).mean())}
                             for v in pd.unique(seg[y == 1])}
        out[name] = m
        if name == primary:
            primary_report = rep
        per = None
        if s.get("cells") is not None and held_out_cells is not None:
            cells = np.asarray(s["cells"])
            per = {}
            for c in pd.unique(cells[y == 1]):
                mk = (cells == c) & (y == 1)
                per[str(c)] = {"n": int(mk.sum()), "recall": float((sc[mk] >= thr1).mean()), "mean_score": float(sc[mk].mean())}
            held = [c for c in per if c in held_out_cells]
            seen = [c for c in per if c not in held_out_cells]

            def pooled(cs):
                n = sum(per[c]["n"] for c in cs)
                return None if not n else sum(per[c]["recall"] * per[c]["n"] for c in cs) / n
            adversarial = {"threshold": "fpr_1pct_on_val", "set": name, "per_cell": per,
                           "recall_at_fpr_0.1pct": pooled(list(per)), "recall_held_out_cells": pooled(held),
                           "recall_train_cells": pooled(seen), "n_probe_fraud_rows": int(y.sum())}
        misses.append(explain(name, sc, y, thr1, roc_auc=rep["roc_auc"], n_val_pos=int(yv.sum()), n_val_neg=int((yv == 0).sum()),
                              threshold_from=cal_src, cells=per, held_out=held_out_cells, segments=m.get("segments")))
    run.set(miss_analysis=misses)
    run.metrics(test_sets=out, threshold_val_1pct_fpr=thr1_global, threshold_val_0_1pct_fpr=thr01)
    if primary_report is not None:
        op = primary_report["operating_points"]
        run.metrics(pr_auc=primary_report["pr_auc"], roc_auc=primary_report["roc_auc"],
                    eer=out[primary]["eer"], primary_test_set=primary,
                    **{"recall_at_1pct_fpr": op["fpr_1pct_on_val"]["recall"],
                       "recall_at_0.1pct_fpr": op["fpr_0.1pct_on_val"]["recall"]},
                    operating_points=op, segments=out[primary].get("segments", {}))
    if adversarial:
        run.metrics(adversarial=adversarial, adversarial_recall=adversarial["recall_at_fpr_0.1pct"],
                    adversarial_held_out_recall=adversarial["recall_held_out_cells"])
    for name, m in out.items():
        bits = " ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float))
        print(f"   [{name}] n={m['n']} pos={m['n_pos']} {bits}")
    return primary_report, out, adversarial


def register_media(run, domain: str, family: str, feature_set: str, primary_report, per_set, adversarial,
                   sources, n_train, n_train_pos, params, test_ids, note="", artifacts=None, smoke=False):
    reg_domain = domain + ("__smoke" if smoke else "")
    if primary_report is None:
        run.outcome(None, "not registered: the primary test set was missing or single-class")
        return None
    vid = registry.new_version_id(reg_domain)
    fp = {"n": int(primary_report["n_test"]), "n_pos": int(primary_report["n_test_positive"]),
          "ids_sha1": hashlib.sha1("|".join(sorted(map(str, test_ids))).encode()).hexdigest()[:16]}
    seg = per_set.get(run.rec["metrics"].get("primary_test_set"), {}).get("segments", {})
    version = {
        "version_id": vid, "domain": reg_domain, "dataset_domain": domain, "smoke": smoke, "run_id": run.id,
        "model_family": family, "feature_set": feature_set, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sources": sources, "features": [feature_set], "params": params, "n_train": int(n_train),
        "n_train_fraud": int(n_train_pos), "n_synthetic_train": 0, "n_val": None, "best_iteration": params.get("best_epoch"),
        "test_fingerprint": fp, "test": primary_report, "segment_axis": "attack type", "segments": seg,
        "adversarial": adversarial, "test_sets": per_set, "note": note, "artifacts": artifacts or {},
    }
    entry = registry.register(version, [c["text"] for c in run.rec["changes"]])
    run.outcome(vid, entry["decision"])
    print(f"[registry] {vid}: {entry['decision']}")
    return entry


def custom_cases(name: str, family: str, payload: str) -> pd.DataFrame:
    """Rows of a custom dataset (build_dataset.py) for one family, in the same shape as
    own_cases(): id, label, portion, cell, payload, source, split, meta."""
    from build_dataset import load
    man, df = load(name)
    df = df[df["family"] == family].copy()
    if not len(df):
        raise SystemExit(f"custom dataset {name} has no {family} cases")
    df["payload"] = df["text"] if payload == "text" else df["file"]
    df = df[df["payload"].notna()]
    df["portion"] = np.where(df["label"] == 0, "bonafide", df["portion"])
    df["source"] = f"custom:{man['name']}"
    df["meta"] = [{} for _ in range(len(df))]
    return df[["id", "label", "portion", "cell", "payload", "source", "split", "meta"]].reset_index(drop=True)


def hf_safetensors_dir(model_id: str) -> str:
    """Local copy of a Hugging Face model with its weights in safetensors format.

    transformers >= 4.50 refuses to read pytorch_model.bin unless torch >= 2.6
    (CVE-2025-32434 in torch.load). This project must stay on torch 2.2.x because
    facenet-pytorch 2.6.0 (video-KYC) pins it, and microsoft/wavlm-base-plus and
    openai/clip-vit-base-patch32 publish only .bin weights on their main branch.
    So: download the OFFICIAL main-branch files once, read the .bin with
    torch.load(weights_only=True) (a trusted file from the model's own repo),
    write model.safetensors next to the config, and load from that folder.
    Unofficial "add safetensors" pull requests on the Hub are deliberately not used.
    """
    from huggingface_hub import list_repo_files, snapshot_download
    out = REPO_ROOT / "data" / "generated" / "hf_safetensors" / model_id.replace("/", "__")
    if (out / "model.safetensors").exists():
        return str(out)
    files = list_repo_files(model_id)
    if "model.safetensors" in files:
        return model_id                     # nothing to convert
    keep = [f for f in files if f.endswith((".json", ".txt", ".model")) or f == "pytorch_model.bin"]
    src = Path(snapshot_download(model_id, allow_patterns=keep))
    import shutil
    import torch
    from safetensors.torch import save_file
    out.mkdir(parents=True, exist_ok=True)
    for f in keep:
        if f != "pytorch_model.bin" and (src / f).exists():
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / f, out / f)
    sd = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # clone: tied weights share storage, which safetensors refuses to save
    save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, str(out / "model.safetensors"),
              metadata={"format": "pt", "source": f"{model_id}@main pytorch_model.bin"})
    print(f"   converted {model_id} weights to safetensors -> {out}")
    return str(out)
