"""
FraudShield v2 -- build a custom training dataset from Supabase selections.

The picker in the desktop app sends a spec; this script resolves it to case ids,
optionally shuffles, assigns splits, downloads every artifact (images, audio,
video) to this PC and writes:

  data/custom/<name>/manifest.json   the spec, counts per group / split / label, provenance
  data/custom/<name>/cases.jsonl     one row per case: id, family, label, split, cell, text,
                                     local file path, original artifact URL, transaction rows
  data/custom/<name>/files/...       downloaded artifacts
  data/custom/index.json             list of built datasets

Split strategies:
  keep_portion   fraud: train-portion cases -> train (a hash-chosen 15% -> val), held_out cells -> test;
                 legitimate cases hashed 70/15/15   (default: keeps held-out attack cells unseen)
  random         shuffled 70/15/15 (or --ratios)
  stratified     70/15/15 within each family x label

Every build is a logged run (kind "dataset").

  python backend/defend/v2/build_dataset.py --spec spec.json
  spec = {"name": "voice_docs_v1", "groups": [{"family": "voice_scam"}, {"family": "document_fraud", "split": "held_out"}],
          "shuffle": true, "seed": 42, "max_per_group": 500, "split_strategy": "keep_portion", "download": true}
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402
from media_common import stable_frac  # noqa: E402
import supabase_data as sb  # noqa: E402
from tracker import Run  # noqa: E402

CUSTOM = REPO_ROOT / "data" / "custom"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")[:60] or "dataset"


def assign_splits(df: pd.DataFrame, strategy: str, ratios, seed: int) -> np.ndarray:
    a, b = ratios[0], ratios[0] + ratios[1]
    if strategy == "keep_portion":
        # fraud: train portion -> train/val, held-out cells -> test only.
        # legitimate (bonafide) cases have no held-out portion, so they are hashed 70/15/15 so
        # that every split has negatives (otherwise the test set is single-class).
        f = df["id"].map(stable_frac).to_numpy()
        fraud = np.where(df["split_portion"] == "held_out", "test", np.where(f < 0.85, "train", "val"))
        legit = np.where(f < 0.70, "train", np.where(f < 0.85, "val", "test"))
        return np.where(df["label"].to_numpy() == 1, fraud, legit)
    rng = np.random.default_rng(seed)
    out = np.empty(len(df), dtype=object)
    groups = [df.index] if strategy == "random" else [g.index for _, g in df.groupby(["attack_family", "label"])]
    pos = {ix: i for i, ix in enumerate(df.index)}
    for g in groups:
        idx = np.array([pos[i] for i in g])
        rng.shuffle(idx)
        n = len(idx)
        out[idx[: int(n * a)]] = "train"
        out[idx[int(n * a): int(n * b)]] = "val"
        out[idx[int(n * b):]] = "test"
    return out


def _download(url: str, dest: Path) -> str | None:
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)
    try:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return str(dest)
    except Exception as e:
        print(f"   [download failed] {url}: {e}")
        return None


def build(spec: dict, run) -> Path:
    name = _safe(spec.get("name") or time.strftime("dataset_%Y%m%d_%H%M%S"))
    out = CUSTOM / name
    out.mkdir(parents=True, exist_ok=True)
    seed = int(spec.get("seed", 42))
    run.params(**{k: v for k, v in spec.items() if k != "groups"}, n_groups=len(spec["groups"]))
    run.set(groups_selected=spec["groups"])
    sel = sb.select_ids(spec["groups"], bool(spec.get("shuffle")), seed, spec.get("max_per_group"))
    if not len(sel):
        raise SystemExit("the selection is empty")
    sel = sel.reset_index(drop=True)
    sel["split"] = assign_splits(sel, spec.get("split_strategy", "keep_portion"), spec.get("ratios", [0.7, 0.15, 0.15]), seed)
    if spec.get("shuffle"):
        run.change(f"shuffled the selection with seed {seed}")
    run.change(f"selected {len(sel):,} cases from {sel['attack_family'].nunique()} families; split strategy "
               f"'{spec.get('split_strategy', 'keep_portion')}'")
    full = {r["id"]: r for r in sb.rows_full(list(sel["id"]))}
    rows, jobs = [], []
    for r in sel.itertuples():
        f = full.get(r.id, {})
        art = f.get("artifacts") or {}
        url = art.get("image_url") or art.get("audio_url") or art.get("video_url")
        local = None
        if url and spec.get("download", True):
            ext = Path(url.split("?")[0]).suffix or ".bin"
            local = out / "files" / r.attack_family / f"{r.id}{ext}"
            jobs.append((url, local))
        text = " ".join(x for x in (art.get("subject"), art.get("body")) if x) or None
        rows.append({"id": r.id, "family": r.attack_family, "label": int(r.label), "split": r.split, "portion": r.split_portion,
                     "cell": r.cell, "modality": r.modality, "source_dataset": sb._nn(r.source_dataset), "text": text,
                     "file": str(local.relative_to(REPO_ROOT)) if local else None, "url": url,
                     "reference_photo_url": art.get("reference_photo_url"),
                     "transaction_sequence": f.get("transaction_sequence"), "mutation_params": f.get("mutation_params"),
                     "group": r.group})
    if jobs:
        t0 = time.time()
        with cf.ThreadPoolExecutor(8) as ex:
            done = list(ex.map(lambda j: _download(*j), jobs))
        ok = sum(d is not None for d in done)
        run.change(f"downloaded {ok:,}/{len(jobs):,} artifacts ({time.time() - t0:.0f}s) into {out.relative_to(REPO_ROOT)}\\files")
    with (out / "cases.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    counts = df.groupby(["family", "split", "label"]).size().reset_index(name="n").to_dict("records")
    manifest = {"name": name, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "spec": spec, "n": len(df),
                "n_fraud": int(df["label"].sum()), "families": sorted(df["family"].unique()), "counts": counts,
                "source": "supabase attack_cases (+ attack-artifacts storage)", "run_id": run.id}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    idx_path = CUSTOM / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else []
    idx = [d for d in idx if d["name"] != name] + [{k: manifest[k] for k in ("name", "created_at", "n", "n_fraud", "families", "run_id")}]
    idx_path.write_text(json.dumps(idx, indent=2))
    for sp in ("train", "val", "test"):
        d = df[df["split"] == sp]
        if len(d):
            run.split(sp, len(d), int(d["label"].sum()), by_family=d.groupby("family")["label"].agg(["count", "sum"]).to_dict("index"))
    run.samples("cases", df.drop(columns=["transaction_sequence"]).head(60).to_dict("records"))
    run.data_source(kind="supabase", name="attack_cases", rows=len(df), fraud_rows=int(df["label"].sum()),
                    fingerprint=f"custom:{name}:{len(df)}")
    run.metrics(rows=len(df), fraud_rows=int(df["label"].sum()))
    print(f"built {out} with {len(df):,} cases")
    return out


def load(name: str) -> tuple[dict, pd.DataFrame]:
    d = CUSTOM / _safe(name)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    df = pd.read_json(d / "cases.jsonl", lines=True)
    if "file" in df:
        df["file"] = df["file"].map(lambda p: str(REPO_ROOT / p.replace("\\", "/")) if isinstance(p, str) else None)
    return man, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="path to a JSON spec (or the JSON itself)")
    a = ap.parse_args()
    raw = a.spec.strip()
    spec = json.loads(raw) if raw.startswith("{") else json.loads(Path(raw).read_text(encoding="utf-8"))
    with Run(kind="dataset", domain="custom", name=f"build dataset {spec.get('name', '')}", model_family=None) as run:
        build(spec, run)


if __name__ == "__main__":
    main()
