"""
FraudShield v2 -- PaySim (mobile money) causal feature builder.

PaySim fraud happens only in TRANSFER -> CASH_OUT flows: an account is
drained and the money is moved through a receiving account. In PaySim the
sending account (nameOrig) almost never repeats, so sender velocity is
weak. The receiving account (nameDest) is where the structure is, which is
the mule-receiver signal (roadmap direction D). Every receiver feature
below uses only rows strictly earlier in time.

Feature groups (selectable via --feature-set in train_tabular_v2.py):
  core        type, amount, hour, day, sender balance-before, amount/balance
  balance     PaySim balance-bookkeeping columns, incl. the well-known
              error-balance features. NOTE: these are partly a SIMULATOR
              ARTIFACT (PaySim often leaves fraudulent destination balances
              at 0). They are reported as a separate ablation so no headline
              number silently depends on them.
  receiver    causal mule-receiver features on nameDest
  sender      causal sender features on nameOrig
  v1_equiv    approximately the v1 feature columns, for an apples-to-apples
              comparison on the same chronological split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (causal_count, causal_sum, causal_max, causal_prev, causal_first,
                    causal_unique_count, safe_ratio)

TYPE_CODES = {"PAYMENT": 0, "TRANSFER": 1, "CASH_OUT": 2, "DEBIT": 3, "CASH_IN": 4}

FEATURE_GROUPS = {
    "core": ["type_code", "amount", "log_amount", "hour", "day",
             "oldbalance_orig", "amount_over_orig_balance", "amount_is_round_1000"],
    "balance": ["newbalance_orig", "oldbalance_dest", "newbalance_dest",
                "err_balance_orig", "err_balance_dest", "orig_wiped", "dest_balance_zero_both"],
    "receiver": ["dest_is_merchant", "dest_n_in_prev", "dest_sum_in_prev",
                 "dest_unique_senders_prev", "dest_steps_since_first_seen",
                 "dest_steps_since_prev_in", "dest_max_in_prev", "amount_over_dest_max_prev",
                 "dest_n_transfer_in_prev", "dest_n_as_sender_prev",
                 "dest_in_same_step_prev", "amount_over_dest_mean_prev"],
    "sender": ["orig_n_prev", "orig_steps_since_prev", "orig_sum_prev"],
}
FEATURE_GROUPS["v1_equiv"] = ["type_code", "amount", "log_amount", "hour", "oldbalance_orig",
                              "newbalance_orig", "orig_wiped", "dest_is_merchant",
                              "orig_n_prev", "orig_steps_since_prev"]

FEATURE_SETS = {
    "full": FEATURE_GROUPS["core"] + FEATURE_GROUPS["balance"] + FEATURE_GROUPS["receiver"]
            + FEATURE_GROUPS["sender"],
    "no_balance_artifacts": FEATURE_GROUPS["core"] + FEATURE_GROUPS["receiver"]
                            + FEATURE_GROUPS["sender"],
    "core_only": FEATURE_GROUPS["core"],
    "v1_equiv": FEATURE_GROUPS["v1_equiv"],
}


def load_paysim(path, nrows=None) -> pd.DataFrame:
    dtypes = {"step": np.int32, "type": "category", "amount": np.float32,
              "oldbalanceOrg": np.float32, "newbalanceOrig": np.float32,
              "oldbalanceDest": np.float32, "newbalanceDest": np.float32,
              "isFraud": np.int8, "isFlaggedFraud": np.int8,
              "nameOrig": object, "nameDest": object}
    df = pd.read_csv(path, dtype=dtypes, nrows=nrows)
    # Rows are already in step order in the published file; a stable sort keeps
    # within-step file order as the tie-break time proxy.
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    amt = df["amount"].astype(np.float32)
    out["type_code"] = df["type"].astype(str).map(TYPE_CODES).astype(np.int8)
    out["amount"] = amt
    out["log_amount"] = np.log1p(amt).astype(np.float32)
    out["hour"] = (df["step"] % 24).astype(np.int8)
    out["day"] = (df["step"] // 24).astype(np.int16)
    out["oldbalance_orig"] = df["oldbalanceOrg"]
    out["amount_over_orig_balance"] = safe_ratio(amt, df["oldbalanceOrg"] + 1.0)
    out["amount_is_round_1000"] = ((amt % 1000) == 0).astype(np.int8)

    # balance bookkeeping (ablation group)
    out["newbalance_orig"] = df["newbalanceOrig"]
    out["oldbalance_dest"] = df["oldbalanceDest"]
    out["newbalance_dest"] = df["newbalanceDest"]
    out["err_balance_orig"] = (df["newbalanceOrig"] + amt - df["oldbalanceOrg"]).astype(np.float32)
    out["err_balance_dest"] = (df["oldbalanceDest"] + amt - df["newbalanceDest"]).astype(np.float32)
    out["orig_wiped"] = ((df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)).astype(np.int8)
    out["dest_balance_zero_both"] = ((df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0)).astype(np.int8)

    # receiver (mule) features -- causal
    # integer codes for accounts: same codes for an account whether it sends or receives
    codes, _ = pd.factorize(pd.concat([df["nameOrig"], df["nameDest"]], ignore_index=True))
    n = len(df)
    orig_code = pd.Series(codes[:n].astype(np.int64), index=df.index)
    dest_code = pd.Series(codes[n:].astype(np.int64), index=df.index)
    dest = dest_code
    step = df["step"].astype(np.float32)
    out["dest_is_merchant"] = df["nameDest"].str.startswith("M").astype(np.int8)
    out["dest_n_in_prev"] = causal_count(dest)
    out["dest_sum_in_prev"] = causal_sum(dest, amt)
    out["dest_unique_senders_prev"] = causal_unique_count(dest, orig_code)
    out["dest_steps_since_first_seen"] = (step - causal_first(dest, step)).astype(np.float32)
    out["dest_steps_since_prev_in"] = (step - causal_prev(dest, step)).astype(np.float32)
    out["dest_max_in_prev"] = causal_max(dest, amt)
    out["amount_over_dest_max_prev"] = safe_ratio(amt, out["dest_max_in_prev"])
    is_transfer = (out["type_code"] == TYPE_CODES["TRANSFER"]).astype(np.float32)
    out["dest_n_transfer_in_prev"] = causal_sum(dest, is_transfer)
    out["amount_over_dest_mean_prev"] = safe_ratio(
        amt, safe_ratio(out["dest_sum_in_prev"], out["dest_n_in_prev"]))
    # earlier rows in the SAME step to the same receiver (burst / fan-in)
    ds_key = dest * 1000 + df["step"].astype(np.int64)
    out["dest_in_same_step_prev"] = causal_count(ds_key)

    # pass-through: how often has this receiver previously SENT money?
    # Build one event stream (row as sender, row as receiver) in time order.
    ev_acct = pd.Series(codes.astype(np.int64))
    ev_is_send = np.concatenate([np.ones(n, np.float32), np.zeros(n, np.float32)])
    ev_order = np.concatenate([np.arange(n) * 2, np.arange(n) * 2 + 1])  # send before receive in same row
    ev = pd.DataFrame({"acct": ev_acct.to_numpy(), "is_send": ev_is_send, "order": ev_order})
    ev = ev.sort_values("order", kind="stable")
    sends_prev = causal_sum(ev["acct"], ev["is_send"])
    ev["sends_prev"] = sends_prev
    recv_rows = ev[ev["is_send"] == 0].sort_values("order")
    out["dest_n_as_sender_prev"] = recv_rows["sends_prev"].to_numpy(np.float32)

    # sender features -- causal
    orig = orig_code
    out["orig_n_prev"] = causal_count(orig)
    out["orig_steps_since_prev"] = (step - causal_prev(orig, step)).astype(np.float32)
    out["orig_sum_prev"] = causal_sum(orig, amt)

    out["is_fraud"] = df["isFraud"].astype(np.int8)
    return out
