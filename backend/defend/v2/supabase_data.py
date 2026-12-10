"""
FraudShield v2 -- read-only access to the project's Supabase data for the
desktop app's data picker and the custom-dataset builder.

What lives where (so nobody has to guess):
  Supabase (free tier: ~500 MB database, ~1 GB storage)
    tables   attack_cases (our generated attacks + bonafide, with mutation cells and
             artifact URLs), evaluation_results, evaluation_runs, campaign_runs,
             weakness_log, model_registry, synthetic_customers, attack_campaigns
    storage  attack-artifacts (public: invoice PNGs, voice WAVs, KYC MP4s + reference photos)
             generated-data (private: tar.gz backups of data/generated)
  This PC (D:\\...\\data\\raw, gitignored): the large public datasets -- PaySim, IEEE-CIS,
             ULB, BAF, Elliptic, IBM AML, ASVspoof, In-the-Wild, 140k faces. They do not
             fit the free tier and are read straight from disk by the trainers.
  This PC (data\\custom\\<name>): datasets built in the picker = manifest + rows + files.

Credentials come from the repo's .env / backend/.env (SUPABASE_URL, and
SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY). Nothing here writes to Supabase.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from common import REPO_ROOT

CACHE = REPO_ROOT / "data" / "generated" / "supabase_catalog.parquet"
TABLES = ["attack_cases", "evaluation_results", "evaluation_runs", "campaign_runs", "weakness_log",
          "model_registry", "synthetic_customers", "attack_campaigns"]
BUCKETS = ["attack-artifacts", "customer-identity", "generated-data"]
MODALITY = {"document_fraud": "image", "voice_scam": "audio", "video_kyc_impersonation": "video",
            "phishing_scam": "text", "mule_network": "graph", "transaction_fraud": "transactions",
            "account_takeover": "transactions", "synthetic_identity": "transactions"}


def _env():
    vals = {}
    for p in (REPO_ROOT / ".env", REPO_ROOT / "backend" / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    vals.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    for k in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_ANON_KEY", "VITE_SUPABASE_URL", "VITE_SUPABASE_ANON_KEY"):
        if os.environ.get(k):
            vals[k] = os.environ[k]
    url = vals.get("SUPABASE_URL") or vals.get("VITE_SUPABASE_URL")
    key = vals.get("SUPABASE_SERVICE_ROLE_KEY") or vals.get("SUPABASE_ANON_KEY") or vals.get("VITE_SUPABASE_ANON_KEY")
    if not url or not key:
        raise RuntimeError("Supabase is not configured: set SUPABASE_URL and SUPABASE_ANON_KEY (or SUPABASE_SERVICE_ROLE_KEY) in .env")
    return url.rstrip("/"), key


def _h(key, **extra):
    return {"apikey": key, "Authorization": f"Bearer {key}", **extra}


def rest(table: str, params: dict, page: int = 1000, max_rows: int | None = None) -> list[dict]:
    url, key = _env()
    out, start = [], 0
    while True:
        end = start + page - 1
        r = requests.get(f"{url}/rest/v1/{table}", params=params, timeout=60,
                         headers=_h(key, Range=f"{start}-{end}", **{"Range-Unit": "items"}))
        r.raise_for_status()
        rows = r.json()
        out += rows
        if len(rows) < page or (max_rows and len(out) >= max_rows):
            return out[:max_rows] if max_rows else out
        start += page


def count(table: str) -> int | None:
    url, key = _env()
    try:
        r = requests.head(f"{url}/rest/v1/{table}", params={"select": "*"}, timeout=30,
                          headers=_h(key, Prefer="count=exact", Range="0-0"))
        cr = r.headers.get("content-range", "")
        return int(cr.split("/")[-1]) if "/" in cr and cr.split("/")[-1].isdigit() else None
    except Exception:
        return None


def _cell(mp) -> str:
    if not isinstance(mp, dict):
        return "unknown"
    core = {k: v for k, v in mp.items() if k not in ("extra_fields", "resolved_levels") and not isinstance(v, (dict, list))}
    return "|".join(f"{k}={core[k]}" for k in sorted(core)) or "bonafide"


def catalog_frame(refresh: bool = False, ttl_s: int = 3600) -> pd.DataFrame:
    """One light row per attack case (no heavy JSON), cached locally."""
    if CACHE.exists() and not refresh and time.time() - CACHE.stat().st_mtime < ttl_s:
        return pd.read_parquet(CACHE)
    rows = rest("attack_cases", {"select": "id,attack_family,split_portion,is_fraud,mutation_params,source_dataset,"
                                           "customer_id,generated_by,created_at,"
                                           "image:artifacts->>image_url,audio:artifacts->>audio_url,"
                                           "video:artifacts->>video_url,body:artifacts->>body"})
    df = pd.DataFrame(rows)
    df["cell"] = df["mutation_params"].map(_cell)
    df["label"] = df["is_fraud"].astype(int)
    df["modality"] = df["attack_family"].map(MODALITY).fillna("other")
    df["has_artifact"] = df[["image", "audio", "video", "body"]].notna().any(axis=1)
    df = df.drop(columns=["mutation_params"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE, index=False)
    return df


def catalog(refresh: bool = False) -> dict:
    """Groups for the picker: family -> split -> label -> cell, with counts."""
    df = catalog_frame(refresh)
    fams = []
    for fam, g in df.groupby("attack_family"):
        groups = []
        for (split, lab, cell), h in g.groupby(["split_portion", "label", "cell"]):
            groups.append({"split": split, "label": int(lab), "cell": cell, "n": int(len(h)),
                           "with_artifact": int(h["has_artifact"].sum())})
        fams.append({"family": fam, "modality": MODALITY.get(fam, "other"), "n": int(len(g)),
                     "n_fraud": int(g["label"].sum()), "n_train": int((g["split_portion"] == "train").sum()),
                     "n_held_out": int((g["split_portion"] == "held_out").sum()),
                     "sources": sorted({str(s) for s in g["source_dataset"].dropna().unique()}),
                     "groups": sorted(groups, key=lambda x: (x["split"], -x["label"], x["cell"]))})
    tables = [{"table": t, "rows": count(t)} for t in TABLES]
    return {"families": sorted(fams, key=lambda f: -f["n"]), "tables": tables, "total_cases": int(len(df)),
            "cached_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(CACHE.stat().st_mtime))}


def select_ids(groups: list[dict], shuffle: bool, seed: int, max_per_group: int | None) -> pd.DataFrame:
    """groups: [{family, split?, label?, cell?}] -- any omitted key means 'all'."""
    df = catalog_frame()
    picked = []
    for g in groups:
        m = df["attack_family"] == g["family"]
        if g.get("split") not in (None, "all"):
            m &= df["split_portion"] == g["split"]
        if g.get("label") not in (None, "all"):
            m &= df["label"] == int(g["label"])
        if g.get("cell") not in (None, "all"):
            m &= df["cell"] == g["cell"]
        sub = df[m]
        if shuffle:
            sub = sub.sample(frac=1.0, random_state=seed)
        if max_per_group:
            sub = sub.head(int(max_per_group))
        picked.append(sub.assign(group=json.dumps(g, sort_keys=True)))
    out = pd.concat(picked).drop_duplicates("id") if picked else df.head(0)
    return out.sample(frac=1.0, random_state=seed) if shuffle else out


def rows_full(ids: list[str]) -> list[dict]:
    out = []
    for i in range(0, len(ids), 150):
        chunk = ids[i:i + 150]
        out += rest("attack_cases", {"select": "*", "id": "in.(" + ",".join(f'"{x}"' for x in chunk) + ")"}, page=1000)
    return out


def _nn(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def preview(family: str, split: str | None, label: int | None, cell: str | None, limit: int, shuffle: bool, seed: int):
    sel = select_ids([{"family": family, "split": split, "label": label, "cell": cell}], shuffle, seed, limit)
    full = {r["id"]: r for r in rows_full(list(sel["id"]))}
    out = []
    for r in sel.itertuples():
        f = full.get(r.id, {})
        seq = f.get("transaction_sequence")
        out.append({"id": r.id, "family": r.attack_family, "split": r.split_portion, "label": int(r.label), "cell": r.cell,
                    "modality": r.modality, "source_dataset": _nn(r.source_dataset), "customer_id": _nn(r.customer_id),
                    "artifacts": f.get("artifacts") or {}, "mutation_params": f.get("mutation_params"),
                    "transaction_sequence": (seq[:5] if isinstance(seq, list) else None),
                    "n_transactions": len(seq) if isinstance(seq, list) else None})
    return out


def table_preview(table: str, limit: int = 50) -> list[dict]:
    if table not in TABLES:
        raise ValueError("unknown table")
    order = {"evaluation_results": "created_at.desc", "evaluation_runs": "created_at.desc", "campaign_runs": "created_at.desc",
             "weakness_log": "identified_at.desc", "model_registry": "updated_at.desc"}.get(table)
    params = {"select": "*"} | ({"order": order} if order else {})
    return rest(table, params, page=limit, max_rows=limit)


def storage_list(bucket: str, prefix: str = "", limit: int = 200) -> list[dict]:
    url, key = _env()
    r = requests.post(f"{url}/storage/v1/object/list/{bucket}", timeout=60, headers=_h(key, **{"Content-Type": "application/json"}),
                      data=json.dumps({"prefix": prefix, "limit": limit, "offset": 0, "sortBy": {"column": "name", "order": "asc"}}))
    r.raise_for_status()
    items = r.json()
    base = f"{url}/storage/v1/object/public/{bucket}/"
    return [{"name": i["name"], "folder": i.get("id") is None, "size": (i.get("metadata") or {}).get("size"),
             "mimetype": (i.get("metadata") or {}).get("mimetype"),
             "url": base + (prefix.rstrip("/") + "/" if prefix else "") + i["name"] if i.get("id") else None} for i in items]
