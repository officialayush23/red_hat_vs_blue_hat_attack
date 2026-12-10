"""
FraudShield v2 -- IEEE-CIS (card-not-present) causal feature builder.

v1 kept ~4 of IEEE-CIS's ~430 columns. v2 keeps all of them (C, D, M, V,
card, addr, email, identity) and adds the client-identity construction the
top Kaggle solutions relied on, but CAUSALLY:

  * D1n = day - D1 is (approximately) the card's first-seen day, so
    uid = card1 + addr1 + D1n approximates "one customer".
  * Top solutions aggregated over the WHOLE dataset (train + test). That is
    transductive and uses the future. Here every uid/card aggregate only
    sees earlier rows -- the number will be lower and it will be honest.

Feature sets:
  full       raw columns + normalized D columns + causal uid/card aggregates
  raw_only   raw columns only (ablation: how much do the aggregates add?)
  v1_equiv   roughly what v1 used for IEEE-CIS
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import causal_count, causal_sum, causal_prev, causal_unique_count, safe_ratio

CAT_COLS_TXN = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
                "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]
CAT_COLS_ID = ["id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30",
               "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38",
               "DeviceType", "DeviceInfo"]
DROP = {"TransactionID", "isFraud", "TransactionDT"}

AGG_FEATURES = ["day", "hour", "amt_cents", "D1n", "D4n", "D10n", "D15n",
                "uid_n_prev", "uid_amt_mean_prev", "amt_over_uid_mean_prev",
                "uid_secs_since_prev", "uid_unique_email_prev", "uid_unique_device_prev",
                "card1_n_prev", "card1_amt_mean_prev", "amt_over_card1_mean_prev",
                "card1_unique_addr_prev"]
V1_EQUIV = ["TransactionAmt", "hour", "ProductCD", "card4", "card6", "card1_n_prev",
            "uid_secs_since_prev"]


def load_ieee(txn_path, id_path, nrows=None) -> pd.DataFrame:
    txn = pd.read_csv(txn_path, nrows=nrows)
    ident = pd.read_csv(id_path)
    # downcast floats to keep 590k x 430 comfortably in memory
    for frame in (txn, ident):
        fcols = frame.select_dtypes("float64").columns
        frame[fcols] = frame[fcols].astype(np.float32)
    df = txn.merge(ident, on="TransactionID", how="left")
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list, list]:
    """Returns (features, raw_columns, categorical_columns)."""
    out = pd.DataFrame(index=df.index)
    cat_cols = [c for c in CAT_COLS_TXN + CAT_COLS_ID if c in df.columns]
    raw_cols = [c for c in df.columns if c not in DROP]
    for c in raw_cols:
        if c in cat_cols or df[c].dtype == object:
            # category codes carry no label information; -1 = missing
            out[c] = pd.Series(pd.factorize(df[c].astype("string"))[0], index=df.index).astype(np.int32)
            if c not in cat_cols:
                cat_cols.append(c)
        else:
            out[c] = df[c].astype(np.float32)

    dt = df["TransactionDT"].astype(np.float64)
    day = np.floor(dt / 86400.0)
    amt = df["TransactionAmt"].astype(np.float32)
    out["day"] = day.astype(np.float32)
    out["hour"] = (np.floor(dt / 3600.0) % 24).astype(np.float32)
    out["amt_cents"] = ((amt - np.floor(amt)) * 1000).round().astype(np.float32)
    for d in ("D1", "D4", "D10", "D15"):
        if d in df.columns:
            out[f"{d}n"] = (day - df[d]).astype(np.float32)

    # client identity: card1 + addr1 + D1n (first-seen day of the card)
    uid_str = (df["card1"].astype("string").fillna("na") + "_" +
               df["addr1"].astype("string").fillna("na") + "_" +
               out["D1n"].astype("string").fillna("na"))
    uid = pd.Series(pd.factorize(uid_str)[0], index=df.index)
    card1 = df["card1"].fillna(-1).astype(np.int64)

    out["uid_n_prev"] = causal_count(uid)
    out["uid_amt_mean_prev"] = safe_ratio(causal_sum(uid, amt), out["uid_n_prev"])
    out["amt_over_uid_mean_prev"] = safe_ratio(amt, out["uid_amt_mean_prev"])
    out["uid_secs_since_prev"] = (dt - causal_prev(uid, dt.astype(np.float32))).astype(np.float32)
    email = pd.Series(pd.factorize(df["P_emaildomain"].astype("string"))[0], index=df.index)
    out["uid_unique_email_prev"] = causal_unique_count(uid, email)
    if "DeviceInfo" in df.columns:
        dev = pd.Series(pd.factorize(df["DeviceInfo"].astype("string"))[0], index=df.index)
        out["uid_unique_device_prev"] = causal_unique_count(uid, dev)
    else:
        out["uid_unique_device_prev"] = np.float32(np.nan)
    out["card1_n_prev"] = causal_count(card1)
    out["card1_amt_mean_prev"] = safe_ratio(causal_sum(card1, amt), out["card1_n_prev"])
    out["amt_over_card1_mean_prev"] = safe_ratio(amt, out["card1_amt_mean_prev"])
    addr = df["addr1"].fillna(-1).astype(np.int64)
    out["card1_unique_addr_prev"] = causal_unique_count(card1, addr)

    out["is_fraud"] = df["isFraud"].astype(np.int8)
    return out, raw_cols, cat_cols


def feature_columns(feature_set: str, raw_cols: list) -> list:
    if feature_set == "full":
        return raw_cols + [c for c in AGG_FEATURES]
    if feature_set == "raw_only":
        return list(raw_cols)
    if feature_set == "v1_equiv":
        return list(V1_EQUIV)
    raise ValueError(feature_set)
