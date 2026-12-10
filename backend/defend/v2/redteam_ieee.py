"""
FraudShield v2 -- red team for IEEE-CIS (card-not-present).

IEEE-CIS has ~430 columns, most of them anonymised (V, C, D, id_*), so attacks
cannot be written from scratch credibly. Instead every attack row starts from a
REAL LEGITIMATE row from the training period (a template) and the generator
changes only the columns whose meaning is known:

  TransactionAmt, card1 (a new card for card testing), DeviceInfo / DeviceType /
  P_emaildomain / id_31 (identity swap), dist1, C1 / C13 (counts), and D1, which is
  re-derived so the client identity uid = card1 + addr1 + (day - D1) is preserved
  or broken exactly as the typology needs.

Everything else (V columns etc.) is inherited from the legitimate template.
That is a stated limitation: a detector could in principle learn "V-columns of
a legit row + odd amount". The held-out cells measure whether it learned the
attack rather than the template.

Cell = typology | amount band | velocity | identity
  typology  card_testing (new card, many tiny charges, then one cash-out)
            account_takeover (existing customer, new device/email, large charge)
            bust_out (existing customer, rising amounts)
  amount    low | mid | high (of the final / main charge)
  velocity  burst (minutes) | spread (days)
  identity  keep (template device/email) | swap (new device + email)
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "ieee_cis"
TYPOLOGIES = ["card_testing", "account_takeover", "bust_out"]
AMOUNTS = {"low": (20, 150), "mid": (150, 800), "high": (800, 5000)}
VELOCITY = ["burst", "spread"]
IDENTITY = ["keep", "swap"]
ALL_CELLS = ["|".join(c) for c in itertools.product(TYPOLOGIES, AMOUNTS, VELOCITY, IDENTITY)]
HELD_OUT = {"account_takeover|mid|spread|keep", "card_testing|high|spread|swap",
            "bust_out|low|burst|swap", "account_takeover|high|burst|swap"}
TRAIN_CELLS = [c for c in ALL_CELLS if c not in HELD_OUT]

_REPO = Path(__file__).resolve().parents[3]
TEMPLATE_ROWS = int(os.environ.get("FS_IEEE_TEMPLATE_ROWS", "200000"))
DEVICES = ["SM-G960U Build/R16NW", "iOS Device", "Windows", "MacOS", "Moto G (5) Plus Build/NPNS25.137-93-14",
           "rv:11.0", "Trident/7.0", "SAMSUNG SM-J700M Build/MMB29K", "Linux"]
EMAILS = ["protonmail.com", "mail.com", "outlook.es", "anonymous.com", "yahoo.com.mx", "gmail.com", "hotmail.com"]
_templates = None


def _load_templates():
    """Legitimate rows from the first TEMPLATE_ROWS transactions (always inside the
    training period), merged with identity, as the raw schema the loader expects."""
    global _templates
    if _templates is None:
        raw = _REPO / "data" / "raw" / "ieee_cis"
        txn_path = Path(os.environ.get("FS_IEEE_TXN", raw / "train_transaction.csv"))
        id_path = Path(os.environ.get("FS_IEEE_ID", raw / "train_identity.csv"))
        txn = pd.read_csv(txn_path, nrows=TEMPLATE_ROWS)
        ident = pd.read_csv(id_path)
        df = txn.merge(ident, on="TransactionID", how="left")
        _templates = df[(df["isFraud"] == 0) & df["card1"].notna() & df["addr1"].notna() & df["D1"].notna()].reset_index(drop=True)
    return _templates


def generate(counts: dict, seed: int, prefix: str, split: str) -> pd.DataFrame:
    T = _load_templates()
    rng = np.random.default_rng(seed)
    rows = []
    tid = 90_000_000 + seed * 100_000
    for cell, n in counts.items():
        typ, band, vel, ident = cell.split("|")
        lo, hi = AMOUNTS[band]
        for e in range(int(n)):
            base = T.iloc[int(rng.integers(len(T)))].copy()
            day0 = np.floor(base["TransactionDT"] / 86400)
            d1n = day0 - base["D1"]                         # the customer's first-seen day
            k = {"card_testing": int(rng.integers(5, 15)), "account_takeover": int(rng.integers(1, 3)),
                 "bust_out": int(rng.integers(4, 9))}[typ]
            span = 30 * 60 if vel == "burst" else int(rng.integers(2, 15)) * 86400
            offs = np.sort(rng.integers(0, span, size=k))
            if typ == "card_testing":
                card = float(rng.integers(20000, 30000))     # a card the bank has never seen
                d1n = None
            else:
                card = base["card1"]
            new_dev, new_mail = str(rng.choice(DEVICES)), str(rng.choice(EMAILS))
            for j in range(k):
                r = base.copy()
                r["t_offset"] = int(offs[j])
                r["card1"] = card
                if typ == "card_testing":
                    amt = rng.uniform(1, 15) if j < k - 1 else rng.uniform(lo, hi)
                elif typ == "bust_out":
                    amt = lo + (hi - lo) * (j + 1) / k * rng.uniform(0.8, 1.2)
                else:
                    amt = rng.uniform(lo, hi)
                r["TransactionAmt"] = round(float(amt), 2)
                if ident == "swap":
                    r["DeviceInfo"], r["P_emaildomain"] = new_dev, new_mail
                    r["DeviceType"] = "mobile" if "Build" in new_dev or "iOS" in new_dev else "desktop"
                    r["id_31"] = "chrome 63.0" if rng.random() < 0.5 else "mobile safari 11.0"
                    r["dist1"] = float(rng.integers(100, 3000))
                r["C1"] = float((base.get("C1") or 0) + j + 1)
                r["C13"] = float((base.get("C13") or 0) + j + 1)
                r["isFraud"] = 1
                r["TransactionID"] = tid
                tid += 1
                r["_d1n"] = d1n
                r["rt_cell"], r["rt_episode"] = cell, f"{prefix}-{cell}-{e}"
                rows.append(r)
    df = pd.DataFrame(rows)
    df["rt_split"] = split
    return df


def place_in_time(syn: pd.DataFrame, cutoffs, t_min, t_max) -> pd.DataFrame:
    t_val, t_test = cutoffs
    rng = np.random.default_rng(13)
    out = []
    for (split, ep), grp in syn.groupby(["rt_split", "rt_episode"], sort=False):
        lo, hi = (t_min, t_val - 16 * 86400) if split == "train" else (t_test, t_max - 16 * 86400)
        base = float(rng.uniform(lo, max(hi, lo + 3600)))
        g = grp.copy()
        g["TransactionDT"] = (base + g["t_offset"].astype(float)).round()
        day = np.floor(g["TransactionDT"] / 86400)
        # keep the customer's identity (same D1n) or, for a brand-new card, a first-seen day of today
        d1n = pd.to_numeric(g["_d1n"], errors="coerce")
        g["D1"] = np.where(d1n.notna(), day - d1n, 0.0)
        out.append(g.drop(columns=["t_offset", "_d1n"]))
    return pd.concat(out, ignore_index=True)
