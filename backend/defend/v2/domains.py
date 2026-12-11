"""
FraudShield v2 -- every training domain behind one interface.

The research notes this project is built from list six public datasets.
Each one is a DIFFERENT fraud problem, so each is its own domain with its
own model, its own frozen time-based test set, and its own segment axis for
"where did the model get better or worse":

  domain        dataset (Kaggle slug)                               unit scored        time axis
  ------------  --------------------------------------------------  -----------------  -------------
  paysim        ealaxi/paysim1                                      transaction        step (hour)
  ieee_cis      competition ieee-fraud-detection                    card transaction   TransactionDT
  ulb_card      mlg-ulb/creditcardfraud                             card transaction   Time (s)
  baf           sgpjesus/bank-account-fraud-dataset-neurips-2022    account opening    month (0-7)
  elliptic      ellipticco/elliptic-data-set                        bitcoin tx (node)  time_step (1-49)
  ibm_aml       ealtman2019/ibm-transactions-for-anti-money-        transfer (edge)    Timestamp
                laundering-aml  (HI-Small; AMLworld, the successor
                to IBM AMLSim)

Datasets are never merged. Synthetic red-team data is only ever added to a
domain's TRAIN period (see redteam_paysim.py); the frozen test boundaries
are computed from real rows only (common.time_cutoffs).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from common import (REPO_ROOT, epoch_seconds, causal_count, causal_sum, causal_prev, causal_unique_count,
                    safe_ratio, time_cutoffs)
import paysim_features
import ieee_features

RAW = REPO_ROOT / "data" / "raw"


@dataclass
class DomainData:
    name: str
    feats: pd.DataFrame                 # features + is_fraud, sorted by time
    time: np.ndarray                    # time value per row
    feature_sets: dict                  # name -> column list
    categorical: list
    segments: np.ndarray                # per-row segment label for diagnostics
    segment_axis: str
    real_mask: np.ndarray               # False for synthetic rows
    adv_mask: np.ndarray                # True for red-team held-out probe rows
    cutoffs: tuple                      # (t_val, t_test) from real rows
    sources: list = field(default_factory=list)   # data provenance for the ledger
    adv_cells: np.ndarray | None = None
    time_axis: str = ""
    raw_preview: dict | None = None               # a few RAW input rows (before features), for the run record
    events: pd.DataFrame | None = None            # raw events aligned with feats rows (generated domains): for episode replays


def _file_fp(path: Path) -> dict:
    st = path.stat()
    h = hashlib.sha1(f"{path.name}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
    return {"file": str(path.relative_to(REPO_ROOT)) if REPO_ROOT in path.parents else str(path),
            "bytes": st.st_size, "fingerprint": h}


def _find(root: Path, pattern: str) -> Path:
    hits = sorted(root.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root} -- run backend/defend/v2/acquire_v2.py")
    return hits[0]


TIME_AXIS = {"behaviour": "seconds since day 0 of the generated 90 days","custom_tx": "custom split (0 = train, 1 = val, 2 = test)","paysim": "step (simulated hour, 1-743)", "ieee_cis": "TransactionDT (seconds from a reference)",
             "ulb_card": "Time (seconds over 2 days)", "baf": "month (0-7)", "elliptic": "time_step (1-49)",
             "ibm_aml": "Timestamp (unix seconds)"}


def _raw_preview(df: pd.DataFrame, label_col: str, n: int = 12) -> dict:
    lab = df[label_col].to_numpy() if label_col in df else np.zeros(len(df))
    pos = np.where(lab == 1)[0][: n // 2]
    neg = np.where(lab == 0)[0][: n - len(pos)]
    sub = df.iloc[np.concatenate([pos, neg])]
    cols = [c for c in sub.columns if not str(c).startswith("rt_")][:40]
    if "rt_cell" in sub:
        cols = ["rt_cell"] + cols
    sub = sub[cols]
    return {"columns": cols, "rows": sub.astype(object).where(sub.notna(), None).values.tolist(),
            "n_columns_total": int(df.shape[1])}


def _augment(name, df, args, cutoffs, t_min, t_max, sources, label_col):
    """Append red-team rows (raw schema) for --augment-rounds N. Returns
    (df, real_mask, adv_mask, cells) -- caller re-sorts by time."""
    n = len(df)
    real, adv, cells = np.ones(n, bool), np.zeros(n, bool), np.array([""] * n, dtype=object)
    if getattr(args, "augment", None) is None:
        return df, real, adv, cells
    import redteam
    rt = redteam.get(name)
    syn = rt.load_rounds(args.augment)
    if not len(syn):
        print(f"[augment] {name}: no red-team data yet -- run redteam.py --domain {name} init")
        return df, real, adv, cells
    sources.append({"kind": "synthetic_redteam", "rounds": args.augment, "rows": int(len(syn)),
                    "train_rows": int((syn["rt_split"] == "train").sum()),
                    "adv_probe_rows": int((syn["rt_split"] == "adv").sum()),
                    "cells": len(set(syn["rt_cell"])), "held_out_cells": sorted(rt.HELD_OUT)})
    syn = rt.place_in_time(syn, cutoffs, t_min, t_max)
    df = pd.concat([df.assign(rt_split="real", rt_cell=""), syn], ignore_index=True)
    return df, None, None, None


def _masks_after_sort(df):
    if "rt_split" not in df:
        n = len(df)
        return np.ones(n, bool), np.zeros(n, bool), np.array([""] * n, dtype=object)
    return ((df["rt_split"] == "real").to_numpy(), (df["rt_split"] == "adv").to_numpy(),
            df["rt_cell"].fillna("").to_numpy(dtype=object))


def _finish(name, feats, time, feature_sets, cats, segments, axis, sources,
            real_mask=None, adv_mask=None, adv_cells=None, cutoffs=None, raw_preview=None):
    n = len(feats)
    real = np.ones(n, bool) if real_mask is None else np.asarray(real_mask, bool)
    adv = np.zeros(n, bool) if adv_mask is None else np.asarray(adv_mask, bool)
    cut = cutoffs or time_cutoffs(time, real)
    cells = adv_cells if adv_cells is not None else np.array([""] * n, dtype=object)
    return DomainData(name, feats, np.asarray(time, np.float64), feature_sets, cats,
                      np.asarray(segments), axis, real, adv, cut, sources, cells, TIME_AXIS.get(name, ""), raw_preview)


# ------------------------------------------------- graph patterns + behaviour drift
def _with_patterns(feats: pd.DataFrame, sets: dict, extra_graph: pd.DataFrame | None,
                   extra_drift: pd.DataFrame | None, base_set: str = "full"):
    """Append graph-pattern (GFP-style) and behaviour-drift columns and add three feature
    sets next to the existing ones, so each addition is its own ablation:
      <base>+graph+drift, <base>+graph, <base>+drift. Existing set names are unchanged
    (older versions stay comparable)."""
    parts = [feats] + [x.set_axis(feats.index) for x in (extra_graph, extra_drift) if x is not None]
    out = pd.concat(parts, axis=1)
    base = list(sets[base_set])
    g = list(extra_graph.columns) if extra_graph is not None else []
    d = list(extra_drift.columns) if extra_drift is not None else []
    new = {}
    if g and d:
        new[f"{base_set}+graph+drift"] = base + g + d
    if g:
        new[f"{base_set}+graph"] = base + g
    if d:
        new[f"{base_set}+drift"] = base + d
    return out, {**new, **sets}


# ------------------------------------------------------------------ paysim
def load_paysim(args) -> DomainData:
    path = Path(args.paysim or RAW / "paysim" / "PS_20174392719_1491204439457_log.csv")
    df = paysim_features.load_paysim(path, nrows=args.nrows)
    sources = [dict(_file_fp(path), kind="real", rows=int(len(df)))]
    cut = time_cutoffs(df["step"].to_numpy(), None)
    df, *_ = _augment("paysim", df, args, cut, 1, 743, sources, "isFraud")
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    real, adv, cells = _masks_after_sort(df)
    feats = paysim_features.build_features(df)
    from graph_features import graph_pattern_features, behaviour_drift_features
    codes, _ = pd.factorize(pd.concat([df["nameOrig"].astype(str), df["nameDest"].astype(str)], ignore_index=True))
    n = len(df)
    tsec = df["step"].to_numpy(np.float64) * 3600.0
    gfe = graph_pattern_features(codes[:n], codes[n:], tsec, df["amount"].to_numpy(np.float64))
    drift = pd.concat([behaviour_drift_features(df["nameOrig"].to_numpy(), tsec, df["amount"].to_numpy(),
                                                counterparty=df["nameDest"].to_numpy(), prefix="ds_"),
                       behaviour_drift_features(df["nameDest"].to_numpy(), tsec, df["amount"].to_numpy(),
                                                counterparty=df["nameOrig"].to_numpy(), prefix="dr_")], axis=1)
    feats, fsets = _with_patterns(feats, dict(paysim_features.FEATURE_SETS), gfe, drift, "no_balance_artifacts")
    seg = df["type"].astype(str).to_numpy()
    return _finish("paysim", feats, df["step"].to_numpy(), fsets,
                   ["type_code"], seg, "transaction type", sources, real, adv, cells, cut,
                   raw_preview=_raw_preview(df, "isFraud"))


# ---------------------------------------------------------------- ieee_cis
def load_ieee(args) -> DomainData:
    txn = Path(args.ieee_txn or RAW / "ieee_cis" / "train_transaction.csv")
    idp = Path(args.ieee_id or RAW / "ieee_cis" / "train_identity.csv")
    df = ieee_features.load_ieee(txn, idp, nrows=args.nrows)
    sources = [dict(_file_fp(txn), kind="real", rows=int(len(df))), dict(_file_fp(idp), kind="real")]
    t = df["TransactionDT"].to_numpy()
    cut = time_cutoffs(t, None)
    if getattr(args, "augment", None) is not None:
        import os
        os.environ.setdefault("FS_IEEE_TXN", str(txn))
        os.environ.setdefault("FS_IEEE_ID", str(idp))
    df, *_ = _augment("ieee_cis", df, args, cut, float(t.min()), float(t.max()), sources, "isFraud")
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    real, adv, cells = _masks_after_sort(df)
    preview = _raw_preview(df, "isFraud")
    feats, raw_cols, cats = ieee_features.build_features(df.drop(columns=[c for c in ("rt_split", "rt_cell", "rt_episode") if c in df]))
    sets = {fs: ieee_features.feature_columns(fs, raw_cols) for fs in ("full", "raw_only", "v1_equiv")}
    from graph_features import behaviour_drift_features
    dt = df["TransactionDT"].to_numpy(np.float64)
    d1n = np.floor(dt / 86400.0) - df["D1"].to_numpy(np.float64) if "D1" in df else np.zeros(len(df))
    uid = (df["card1"].astype("string").fillna("na") + "_" + df["addr1"].astype("string").fillna("na") + "_"
           + pd.Series(d1n).astype("string").fillna("na").to_numpy())
    cp = df["P_emaildomain"].astype("string").fillna("na").to_numpy() if "P_emaildomain" in df else None
    drift = behaviour_drift_features(uid.to_numpy(), dt, df["TransactionAmt"].to_numpy(), counterparty=cp, prefix="du_")
    feats, sets = _with_patterns(feats, sets, None, drift, "full")
    return _finish("ieee_cis", feats, df["TransactionDT"].to_numpy(), sets, cats,
                   df["ProductCD"].astype(str).to_numpy(), "ProductCD", sources, real, adv, cells, cut, raw_preview=preview)


# ---------------------------------------------------------------- ulb_card
def load_ulb(args) -> DomainData:
    """European cardholders, Sept 2013, 2 days, 284,807 tx, 492 fraud. V1-V28
    are PCA components, so the only engineerable columns are Time and Amount."""
    path = Path(args.ulb or _find(RAW / "ulb_card", "creditcard.csv"))
    df = pd.read_csv(path, nrows=args.nrows).sort_values("Time", kind="stable").reset_index(drop=True)
    f = pd.DataFrame(index=df.index)
    vcols = [f"V{i}" for i in range(1, 29)]
    for c in vcols + ["Amount"]:
        f[c] = df[c].astype(np.float32)
    f["log_amount"] = np.log1p(df["Amount"]).astype(np.float32)
    f["hour"] = ((df["Time"] // 3600) % 24).astype(np.float32)
    f["amount_cents"] = ((df["Amount"] * 100) % 100).round().astype(np.float32)
    # no customer id exists: causal "same amount seen recently" is the only velocity proxy
    amt_key = (df["Amount"] * 100).round().astype(np.int64)
    f["same_amount_n_prev"] = causal_count(amt_key)
    f["is_fraud"] = df["Class"].astype(np.int8)
    sets = {"full": vcols + ["Amount", "log_amount", "hour", "amount_cents", "same_amount_n_prev"],
            "pca_only": vcols}
    seg = pd.cut(df["Amount"], [-1, 10, 100, 1000, 1e9], labels=["<10", "10-100", "100-1k", ">1k"]).astype(str)
    return _finish("ulb_card", f, df["Time"].to_numpy(), sets, [], seg.to_numpy(), "amount band",
                   [dict(_file_fp(path), kind="real", rows=int(len(df)))], raw_preview=_raw_preview(df, "Class"))


# --------------------------------------------------------------------- baf
BAF_CATS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]


def _read_sampled(path, nrows, seed=7) -> pd.DataFrame:
    """--nrows for files sorted by time (BAF by month, IBM AML by timestamp): the first N rows
    cover only the first days/months, which left validation and test EMPTY in the 2026-12-11
    -Quick run. Sample N rows uniformly across the whole file instead, keeping file order."""
    df = pd.read_csv(path)
    if nrows and nrows < len(df):
        df = df.sample(n=int(nrows), random_state=seed).sort_index().reset_index(drop=True)
    return df


def load_baf(args) -> DomainData:
    """Bank Account Fraud (NeurIPS 2022), Base variant: 1M account-opening
    applications over 8 months. Published protocol trains on months 0-5 and
    tests on 6-7; here months 0-4 train, 5 val, 6-7 test."""
    path = Path(args.baf or _find(RAW / "baf", "Base.csv"))
    df = _read_sampled(path, args.nrows)
    df = df.sort_values("month", kind="stable").reset_index(drop=True)
    f = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c in ("fraud_bool",):
            continue
        if c in BAF_CATS:
            f[c] = pd.Series(pd.factorize(df[c].astype("string"))[0], index=df.index).astype(np.int32)
        else:
            f[c] = df[c].astype(np.float32)
    # -1 is BAF's missing-value sentinel in several columns
    for c in ("prev_address_months_count", "current_address_months_count", "bank_months_count",
              "session_length_in_minutes", "device_distinct_emails_8w"):
        if c in f:
            f[c] = f[c].where(f[c] >= 0)
    f["is_fraud"] = df["fraud_bool"].astype(np.int8)
    base = [c for c in f.columns if c not in ("is_fraud", "month")]
    sets = {"full": base, "no_device": [c for c in base if not c.startswith("device")]}
    month = df["month"].to_numpy()
    cut = (5.0, 6.0)
    return _finish("baf", f, month, sets, [c for c in BAF_CATS if c in f], df["source"].astype(str).to_numpy(),
                   "application source", [dict(_file_fp(path), kind="real", rows=int(len(df)))], cutoffs=cut,
                   raw_preview=_raw_preview(df, "fraud_bool"))


# ---------------------------------------------------------------- elliptic
def load_elliptic(args) -> DomainData:
    """Elliptic Bitcoin: 203,769 tx nodes, 234,355 edges, 49 time steps; 2%
    illicit, 21% licit, rest unknown (dropped from training/eval). Standard
    temporal protocol: train on early steps, test on 35-49 (includes the dark
    market shutdown at step 43 that every published model fails on)."""
    root = Path(args.elliptic or RAW / "elliptic")
    fpath = _find(root, "elliptic_txs_features.csv")
    cpath = _find(root, "elliptic_txs_classes.csv")
    epath = _find(root, "elliptic_txs_edgelist.csv")
    feats_raw = pd.read_csv(fpath, header=None)
    feats_raw.columns = ["txId", "time_step"] + [f"local_{i}" for i in range(1, 94)] + \
                        [f"agg_{i}" for i in range(1, 73)]
    classes = pd.read_csv(cpath)
    edges = pd.read_csv(epath)
    df = feats_raw.merge(classes, on="txId", how="left")
    # graph structure features (labels never used): degree and neighbour means
    idx = pd.Series(np.arange(len(df)), index=df["txId"])
    src = idx.reindex(edges["txId1"]).to_numpy()
    dst = idx.reindex(edges["txId2"]).to_numpy()
    ok = ~(np.isnan(src) | np.isnan(dst))
    src, dst = src[ok].astype(int), dst[ok].astype(int)
    n = len(df)
    f = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c.startswith(("local_", "agg_")):
            f[c] = df[c].astype(np.float32)
    f["in_degree"] = np.bincount(dst, minlength=n).astype(np.float32)
    f["out_degree"] = np.bincount(src, minlength=n).astype(np.float32)
    local = df[[f"local_{i}" for i in range(1, 11)]].to_numpy(np.float32)
    for name, a, b in (("in", dst, src), ("out", src, dst)):
        sums = np.zeros_like(local)
        np.add.at(sums, a, local[b])
        deg = np.bincount(a, minlength=n).astype(np.float32)[:, None]
        mean = np.where(deg > 0, sums / np.maximum(deg, 1), np.nan)
        for i in range(local.shape[1]):
            f[f"nbr_{name}_mean_local_{i+1}"] = mean[:, i].astype(np.float32)
    lab = df["class"].astype(str)
    keep = lab.isin(["1", "2"]).to_numpy()
    f["is_fraud"] = (lab == "1").astype(np.int8)
    f, ts = f[keep].reset_index(drop=True), df.loc[keep, "time_step"].to_numpy()
    order = np.argsort(ts, kind="stable")
    f, ts = f.iloc[order].reset_index(drop=True), ts[order]
    local_cols = [c for c in f.columns if c.startswith("local_")]
    graph_cols = ["in_degree", "out_degree"] + [c for c in f.columns if c.startswith("nbr_")]
    agg_cols = [c for c in f.columns if c.startswith("agg_")]
    sets = {"full": local_cols + agg_cols + graph_cols, "local_only": local_cols,
            "local_plus_graph": local_cols + graph_cols}
    seg = np.where(ts >= 43, "after_step_43", "before_step_43")
    return _finish("elliptic", f, ts, sets, [], seg, "dark-market shutdown (step 43)",
                   [dict(_file_fp(p), kind="real") for p in (fpath, cpath, epath)], cutoffs=(31.0, 35.0))


# ----------------------------------------------------------------- ibm_aml
def load_ibm_aml(args) -> DomainData:
    """IBM AMLworld HI-Small: ~5M transfers, laundering rate ~0.1%. Scored per
    transfer (edge); every account feature is causal."""
    path = Path(args.ibm_aml or _find(RAW / "ibm_aml", "HI-Small_Trans.csv"))
    df = _read_sampled(path, args.nrows)
    import redteam_ibm
    df.columns = redteam_ibm.COLS
    sources = [dict(_file_fp(path), kind="real", rows=int(len(df)))]
    t_real = epoch_seconds(pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")).to_numpy()
    cut = time_cutoffs(t_real, None)
    df, *_ = _augment("ibm_aml", df, args, cut, float(t_real.min()), float(t_real.max()), sources, "Is Laundering")
    df["t"] = epoch_seconds(pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M"))
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    real, adv, cells = _masks_after_sort(df)
    preview = _raw_preview(df, "Is Laundering")
    df = df.rename(columns=dict(zip(redteam_ibm.COLS, ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv",
                                                       "cur_recv", "amt_paid", "cur_paid", "fmt", "is_laundering"])))
    codes, _ = pd.factorize(pd.concat([df["from_bank"].astype(str) + "_" + df["from_acct"].astype(str),
                                       df["to_bank"].astype(str) + "_" + df["to_acct"].astype(str)],
                                      ignore_index=True))
    n = len(df)
    src = pd.Series(codes[:n].astype(np.int64))
    dst = pd.Series(codes[n:].astype(np.int64))
    t = df["t"].astype(np.float64)
    amt = df["amt_paid"].astype(np.float32)
    f = pd.DataFrame(index=df.index)
    f["log_amount"] = np.log1p(amt).astype(np.float32)
    f["amount_round_100"] = ((amt % 100) == 0).astype(np.int8)
    f["hour"] = ((t // 3600) % 24).astype(np.float32)
    f["weekday"] = ((t // 86400 + 4) % 7).astype(np.float32)
    f["fmt"] = pd.Series(pd.factorize(df["fmt"])[0]).astype(np.int32)
    f["cur_paid"] = pd.Series(pd.factorize(df["cur_paid"])[0]).astype(np.int32)
    f["currency_mismatch"] = (df["cur_paid"] != df["cur_recv"]).astype(np.int8)
    f["cross_bank"] = (df["from_bank"] != df["to_bank"]).astype(np.int8)
    f["self_transfer"] = (src == dst).astype(np.int8)
    tf = t.astype(np.float32)
    for name, key, other in (("src", src, dst), ("dst", dst, src)):
        f[f"{name}_n_prev"] = causal_count(key)
        f[f"{name}_amt_mean_prev"] = safe_ratio(causal_sum(key, amt), f[f"{name}_n_prev"])
        f[f"{name}_amt_ratio"] = safe_ratio(amt, f[f"{name}_amt_mean_prev"])
        f[f"{name}_secs_since_prev"] = (tf - causal_prev(key, tf)).astype(np.float32)
        f[f"{name}_unique_cp_prev"] = causal_unique_count(key, other)
    # pass-through: how much has the SENDER received before it sends now?
    ev = pd.DataFrame({"acct": np.concatenate([dst.to_numpy(), src.to_numpy()]),
                       "recv_amt": np.concatenate([amt, np.zeros(n, np.float32)]),
                       "order": np.concatenate([np.arange(n) * 2, np.arange(n) * 2 + 1])}).sort_values("order")
    ev["recv_prev"] = causal_sum(ev["acct"], ev["recv_amt"])
    f["src_received_prev"] = ev[ev["order"] % 2 == 1].sort_values("order")["recv_prev"].to_numpy(np.float32)
    f["src_out_over_in"] = safe_ratio(amt, f["src_received_prev"])
    allc = list(f.columns)
    sets = {"full": allc,
            "no_account_history": [c for c in allc if not c.startswith(("src_", "dst_"))]}
    from graph_features import graph_pattern_features, behaviour_drift_features
    gfe = graph_pattern_features(src.to_numpy(), dst.to_numpy(), t.to_numpy(), amt.to_numpy(np.float64))
    drift = pd.concat([behaviour_drift_features(src.to_numpy(), t.to_numpy(), amt.to_numpy(), counterparty=dst.to_numpy(), prefix="ds_"),
                       behaviour_drift_features(dst.to_numpy(), t.to_numpy(), amt.to_numpy(), counterparty=src.to_numpy(), prefix="dr_")], axis=1)
    f, sets = _with_patterns(f, sets, gfe, drift, "full")
    f["is_fraud"] = df["is_laundering"].astype(np.int8).to_numpy()
    return _finish("ibm_aml", f, t.to_numpy(), sets, ["fmt", "cur_paid"], df["fmt"].astype(str).to_numpy(),
                   "payment format", sources, real, adv, cells, cut, raw_preview=preview)


# --------------------------------------------------------------- custom_tx
V1_COLS = ["amount", "log_amount", "hour_of_day", "oldbalance_orig", "newbalance_orig", "balance_delta_orig",
           "orig_balance_wiped", "dest_is_merchant", "dest_balance_delta", "identity_match_score",
           "entity_txn_count_so_far", "time_since_prev_txn_same_entity", "is_first_txn_for_entity"]
V1_CATS = ["txn_type", "card_type", "card_network", "product_cd", "source_dataset"]


def load_custom_tx(args) -> DomainData:
    """Transaction-style families picked in the data picker (transaction_fraud, account_takeover,
    synthetic_identity, mule_network). Their rows are in the v1 feature schema and are all fraud,
    so legitimate rows come from data/processed/features.parquet (real PaySim / IEEE-CIS rows in the
    same schema), 10 per fraud row, matched by source dataset. Splits follow the custom dataset's
    split column (keep_portion by default: held-out mutation cells are test-only)."""
    if not getattr(args, "custom", None):
        raise FileNotFoundError("custom_tx needs --custom <dataset name>")
    from build_dataset import load
    man, cases = load(args.custom)
    tx = cases[cases["family"].isin(["transaction_fraud", "account_takeover", "synthetic_identity", "mule_network"])]
    rows = []
    for r in tx.itertuples():
        for t in (r.transaction_sequence or []):
            rows.append(dict(t, _case=r.id, _split=r.split, _cell=f"{r.family}|{r.cell}", is_fraud=1))
    if not rows:
        raise FileNotFoundError(f"custom dataset {args.custom} has no transaction-style cases")
    pos = pd.DataFrame(rows)
    fp = REPO_ROOT / "data" / "processed" / "features.parquet"
    if not fp.exists():
        raise FileNotFoundError("data/processed/features.parquet missing (run backend/defend/features/build_features.py)")
    legit = pd.read_parquet(fp, columns=V1_COLS + V1_CATS + ["is_fraud"])
    legit = legit[legit["is_fraud"] == 0]
    negs = []
    for src, n in pos["source_dataset"].fillna("paysim").value_counts().items():
        pool = legit[legit["source_dataset"] == src]
        negs.append(pool.sample(min(len(pool), 10 * n), random_state=7))
    neg = pd.concat(negs, ignore_index=True)
    f = np.random.default_rng(7).random(len(neg))
    neg["_split"] = np.where(f < 0.7, "train", np.where(f < 0.85, "val", "test"))
    neg["_cell"] = "legit"
    df = pd.concat([pos, neg], ignore_index=True)
    feats = pd.DataFrame(index=df.index)
    for c in V1_COLS:
        feats[c] = pd.to_numeric(df.get(c), errors="coerce").astype(np.float32)
    for c in V1_CATS:
        feats[c] = pd.Series(pd.factorize(df.get(c).astype("string"))[0], index=df.index).astype(np.int32)
    feats["is_fraud"] = df["is_fraud"].astype(np.int8)
    t = df["_split"].map({"train": 0.0, "val": 1.0, "test": 2.0}).to_numpy()
    cols = V1_COLS + V1_CATS
    sets = {"full": cols, "no_source": [c for c in cols if c != "source_dataset"]}
    src = [{"kind": "custom", "name": man["name"], "rows": int(len(pos)), "fraud_rows": int(len(pos)),
            "fingerprint": f"custom:{man['name']}:{man['n']}"},
           dict(_file_fp(fp), kind="real", name="legitimate rows from features.parquet", rows=int(len(neg)))]
    return _finish("custom_tx", feats, t, sets, [c for c in V1_CATS if c in cols], df["_cell"].to_numpy(), "attack family | cell",
                   src, cutoffs=(1.0, 2.0), raw_preview=_raw_preview(df.drop(columns=["_case"]), "is_fraud"))


# --------------------------------------------------------------- behaviour (generated histories)
def load_behaviour(args) -> DomainData:
    """Customer histories with attacks inside them (redteam_behaviour.py). Every feature is
    computed causally from raw fields: device, location, beneficiary, amount, time."""
    from graph_features import graph_pattern_features, behaviour_drift_features
    path = REPO_ROOT / "data" / "generated" / "behaviour_v2" / "transactions.parquet"
    if not path.exists():
        raise FileNotFoundError("run backend/defend/v2/redteam_behaviour.py first")
    df = pd.read_parquet(path)
    df["extra_round"] = 0
    k = getattr(args, "augment", None) or 0
    extras = [path.parent / f"extra_round_{r}.parquet" for r in range(1, k + 1)]
    missing = [str(p.name) for p in extras if not p.exists()]
    if missing:
        raise FileNotFoundError(f"adaptive rounds requested but not generated: {missing}")
    if extras:
        df = pd.concat([df] + [pd.read_parquet(p) for p in extras], ignore_index=True)
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    if args.nrows:
        df = df[df["day"] < max(20, int(90 * min(1.0, args.nrows / max(1, len(df)))))].reset_index(drop=True)
    t = df["ts"].to_numpy(np.float64)
    amt = df["amount"].to_numpy(np.float64)
    cust, ben, dev = df["customer_id"].astype(str), df["beneficiary_id"].astype(str), df["device_id"].astype(str)
    f = pd.DataFrame(index=df.index)
    f["log_amount"] = np.log1p(amt).astype(np.float32)
    f["hour"] = ((t % 86400) / 3600).astype(np.float32)
    f["weekday"] = ((t // 86400) % 7).astype(np.float32)
    for c in ("txn_type", "channel", "country", "merchant_category"):
        f[c] = pd.Series(pd.factorize(df[c].astype(str))[0]).astype(np.int32)
    f["foreign"] = (df["country"] != "IN").astype(np.int8)
    raw = list(f.columns)
    # identity / device / payee history of the PAYING customer (all causal)
    pair = lambda a, b: (~pd.DataFrame({"a": a.to_numpy(), "b": b.to_numpy()}).duplicated()).astype(np.float32).to_numpy()  # noqa: E731
    f["new_device_for_customer"] = pair(cust, dev)
    f["new_beneficiary_for_customer"] = pair(cust, ben)
    f["new_country_for_customer"] = pair(cust, df["country"].astype(str))
    f["new_city_for_customer"] = pair(cust, df["city"].astype(str))
    f["customer_devices_so_far"] = causal_unique_count(cust, dev)
    f["customer_n_prev"] = causal_count(cust)
    f["customer_age_s"] = (t - pd.Series(t).groupby(cust.to_numpy()).transform("first").to_numpy()).astype(np.float32)
    f["device_customers_so_far"] = causal_unique_count(dev, cust)          # one device, many accounts = shared device
    # the RECEIVING side (mules): how many distinct payers, how new is the payee
    f["beneficiary_payers_so_far"] = causal_unique_count(ben, cust)
    f["beneficiary_n_prev"] = causal_count(ben)
    first_seen = pd.concat([pd.Series(t, index=cust.to_numpy()), pd.Series(t, index=ben.to_numpy())]).groupby(level=0).min()
    f["beneficiary_age_s"] = (t - first_seen.reindex(ben.to_numpy()).to_numpy()).astype(np.float32)
    history = [c for c in f.columns if c not in raw]
    codes, _ = pd.factorize(pd.concat([cust, ben], ignore_index=True))
    n = len(df)
    g = graph_pattern_features(codes[:n], codes[n:], t, amt)
    d = pd.concat([behaviour_drift_features(cust.to_numpy(), t, amt, counterparty=ben.to_numpy(), prefix="d_"),
                   behaviour_drift_features(ben.to_numpy(), t, amt, counterparty=cust.to_numpy(), prefix="r_")], axis=1)
    f = pd.concat([f, g.set_axis(f.index), d.set_axis(f.index)], axis=1)
    f["is_fraud"] = df["is_fraud"].astype(np.int8).to_numpy()
    G, D = list(g.columns), list(d.columns)
    sets = {"full": raw + history + G + D, "no_drift": raw + history + G, "no_graph": raw + history + D,
            "no_history": raw + G + D, "raw_only": raw}
    seg = np.where(df["is_fraud"] == 1, df["family"] + " | " + df["cell"] + np.where(df["held_out_cell"], " [held-out]", ""), "legit")
    cut = (60 * 86400.0, 75 * 86400.0)
    real = (df["extra_round"] == 0).to_numpy()            # adaptive rows are training-only, never in val/test
    src = [dict(kind="synthetic", name="behaviour red team v2 (data/generated/behaviour_v2)", rows=int(real.sum()),
                fraud_rows=int(df.loc[real, "is_fraud"].sum()))]
    for r in range(1, k + 1):
        m = df["extra_round"] == r
        src.append(dict(kind="synthetic", name=f"adaptive round {r} (training period only)", rows=int(m.sum()),
                        fraud_rows=int(df.loc[m, "is_fraud"].sum())))
    dd = _finish("behaviour", f, t, sets, ["txn_type", "channel", "country", "merchant_category"], seg,
                 "attack family | cell", src, real_mask=real, cutoffs=cut, raw_preview=_raw_preview(df, "is_fraud"))
    keep = ["event_id", "ts", "customer_id", "beneficiary_id", "amount", "txn_type", "channel", "country", "city", "device_id",
            "merchant_category", "is_fraud", "family", "cell", "held_out_cell", "scenario_id", "victim_leg", "extra_round"]
    ev = df[[c for c in keep if c in df.columns]].copy()
    # facts the detector derived itself (shown next to each step; computed causally above)
    for c in ("new_device_for_customer", "new_beneficiary_for_customer", "new_country_for_customer", "device_customers_so_far",
              "beneficiary_payers_so_far", "d_amount_drift", "g_passthrough_ratio", "g_src_fanin_w"):
        if c in f.columns:
            ev["f_" + c] = f[c].to_numpy()
    dd.events = ev
    return dd


LOADERS = {"behaviour": load_behaviour, "custom_tx": load_custom_tx, "paysim": load_paysim, "ieee_cis": load_ieee, "ulb_card": load_ulb, "baf": load_baf,
           "elliptic": load_elliptic, "ibm_aml": load_ibm_aml}

DEFAULT_PLAN = {
    "behaviour": ["full", "no_drift", "no_graph", "no_history", "raw_only"],
    "custom_tx": ["full"],
    "paysim": ["no_balance_artifacts+graph+drift", "no_balance_artifacts+graph", "no_balance_artifacts+drift",
               "full", "no_balance_artifacts", "v1_equiv"],
    "ieee_cis": ["full+drift", "full", "raw_only", "v1_equiv"],
    "ulb_card": ["full", "pca_only"],
    "baf": ["full", "no_device"],
    "elliptic": ["full", "local_only", "local_plus_graph"],
    "ibm_aml": ["full+graph+drift", "full+graph", "full+drift", "full", "no_account_history"],
}

LGBM_PARAMS = {
    "default": dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                    max_bin=255, verbose=-1, seed=42),
    "ieee_cis": dict(objective="binary", learning_rate=0.03, num_leaves=255, min_child_samples=100,
                     feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
                     max_bin=255, verbose=-1, seed=42),
    "ulb_card": dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=50,
                     feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                     verbose=-1, seed=42),
    "elliptic": dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=20,
                     feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42),
}
