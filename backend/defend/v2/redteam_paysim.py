"""
FraudShield v2 -- adaptive red team for the PaySim domain.

Generates attack episodes directly in PaySim's raw schema, so they pass
through exactly the same causal feature builder as real rows. Nothing is
pre-featurized, nothing is hand-scored.

Attack space (a CELL = typology | amount band | timing | destination mode):
  typology   drain_cashout   victim drained by TRANSFER, mule CASH_OUTs
             mule_fanin      several victims -> one mule -> cash-out
             smurfing        one victim, many small transfers to several mules
             camouflage      partial drain, mule has prior legitimate history
  amount     low (<10k) | mid (10k-200k) | high (>200k)
  timing     burst (same hour) | spread (6-24 hours)
  dest_mode  zero        destination balances left at 0 (PaySim's own artifact)
             consistent  destination balances updated correctly (defeats the
                         balance-error shortcut)

HELD_OUT cells are never generated for training. They exist only in the
frozen PROBE set, which is generated once with a fixed seed and placed in
the TEST period, so "did adaptation generalise to attacks it never trained
on?" has one fixed answer per model version.

The red-team POLICY is a Thompson-sampling bandit over TRAIN-allowed cells:
each cell has a Beta(miss, hit) posterior updated from the champion's
recall on that cell's probe rows. Each round's generation budget goes to the
cells the current model most likely misses. (Bandit state never uses
held-out cells.)

CLI (shared with every domain, see redteam.py):
  python backend/defend/v2/redteam.py --domain paysim init
  python backend/defend/v2/redteam.py --domain paysim round --budget 600
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

NAME = "paysim"

TYPOLOGIES = ["drain_cashout", "mule_fanin", "smurfing", "camouflage"]
AMOUNTS = {"low": (500, 10_000), "mid": (10_000, 200_000), "high": (200_000, 2_000_000)}
TIMINGS = ["burst", "spread"]
DEST_MODES = ["zero", "consistent"]
ALL_CELLS = ["|".join(c) for c in itertools.product(TYPOLOGIES, AMOUNTS, TIMINGS, DEST_MODES)]
HELD_OUT = {
    "camouflage|high|spread|consistent",
    "camouflage|mid|burst|consistent",
    "smurfing|low|spread|consistent",
    "mule_fanin|mid|spread|consistent",
    "drain_cashout|low|burst|consistent",
}
TRAIN_CELLS = [c for c in ALL_CELLS if c not in HELD_OUT]
COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
        "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]


# --------------------------------------------------------------- generator
class _Gen:
    def __init__(self, seed: int, prefix: str):
        self.rng = np.random.default_rng(seed)
        self.prefix = prefix
        self.k = 0

    def acct(self, kind="C"):
        self.k += 1
        return f"{kind}9{self.prefix}{self.k:07d}"

    def amount(self, band):
        lo, hi = AMOUNTS[band]
        a = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        if self.rng.random() < 0.3:
            a = round(a, -3) or a
        return round(a, 2)

    def offsets(self, timing, n):
        if timing == "burst":
            return np.zeros(n, int)
        return np.sort(self.rng.integers(0, self.rng.integers(6, 25), size=n))


def _row(step, typ, amt, orig, ob, nb, dest, od, nd, fraud):
    return dict(step=int(step), type=typ, amount=float(amt), nameOrig=orig, oldbalanceOrg=float(ob),
                newbalanceOrig=float(nb), nameDest=dest, oldbalanceDest=float(od),
                newbalanceDest=float(nd), isFraud=int(fraud), isFlaggedFraud=int(amt > 200_000 and typ == "TRANSFER"))


def _dest_bal(mode, od, amt, incoming=True):
    if mode == "zero":
        return 0.0, 0.0
    return od, (od + amt) if incoming else max(od - amt, 0.0)


def generate_episode(g: _Gen, cell: str, episode: str) -> list[dict]:
    typ, band, timing, mode = cell.split("|")
    rows = []
    if typ in ("drain_cashout", "camouflage"):
        victim, mule = g.acct(), g.acct()
        bal = g.amount(band) * (1.0 if typ == "drain_cashout" else g.rng.uniform(1.5, 3.0))
        amt = bal if typ == "drain_cashout" else round(bal * g.rng.uniform(0.3, 0.7), 2)
        mule_bal = 0.0
        off = g.offsets(timing, 2)
        if typ == "camouflage":
            # mule builds a legitimate-looking history first (label 0)
            for j in range(int(g.rng.integers(2, 5))):
                dep = g.amount("low")
                rows.append(_row(-int(g.rng.integers(30, 120)), "CASH_IN", dep, mule, mule_bal,
                                 mule_bal + dep, g.acct("M"), 0, 0, 0))
                mule_bal += dep
        od, nd = _dest_bal(mode, mule_bal, amt)
        rows.append(_row(off[0], "TRANSFER", amt, victim, bal, bal - amt, mule, od, nd, 1))
        mule_bal += amt
        od2, nd2 = _dest_bal(mode, 0.0, amt)
        rows.append(_row(off[1], "CASH_OUT", amt, mule, mule_bal, mule_bal - amt, g.acct(), od2, nd2, 1))
    elif typ == "mule_fanin":
        mule = g.acct()
        k = int(g.rng.integers(3, 8))
        off = g.offsets(timing, k + 1)
        mule_bal, total = 0.0, 0.0
        for j in range(k):
            bal = g.amount(band)
            od, nd = _dest_bal(mode, mule_bal, bal)
            rows.append(_row(off[j], "TRANSFER", bal, g.acct(), bal, 0.0, mule, od, nd, 1))
            mule_bal += bal
            total += bal
        od2, nd2 = _dest_bal(mode, 0.0, total)
        rows.append(_row(off[-1], "CASH_OUT", total, mule, mule_bal, 0.0, g.acct(), od2, nd2, 1))
    else:  # smurfing
        victim = g.acct()
        k = int(g.rng.integers(4, 10))
        bal = g.amount(band) * k
        off = g.offsets(timing, k)
        mules = [g.acct() for _ in range(int(g.rng.integers(2, 4)))]
        mbal = {m: 0.0 for m in mules}
        for j in range(k):
            m = mules[j % len(mules)]
            amt = round(bal / k * g.rng.uniform(0.8, 1.2), 2)
            amt = min(amt, bal)
            od, nd = _dest_bal(mode, mbal[m], amt)
            rows.append(_row(off[j], "TRANSFER", amt, victim, bal, bal - amt, m, od, nd, 1))
            bal -= amt
            mbal[m] += amt
        for m in mules:
            od2, nd2 = _dest_bal(mode, 0.0, mbal[m])
            rows.append(_row(int(off[-1]) + 1, "CASH_OUT", mbal[m], m, mbal[m], 0.0, g.acct(), od2, nd2, 1))
    for r in rows:
        r["rt_cell"] = cell
        r["rt_episode"] = episode
    return rows


def generate(cells_counts: dict, seed: int, prefix: str, split: str) -> pd.DataFrame:
    g = _Gen(seed, prefix)
    rows = []
    for cell, n in cells_counts.items():
        for e in range(int(n)):
            rows += generate_episode(g, cell, f"{prefix}-{cell}-{e}")
    df = pd.DataFrame(rows)
    df["rt_split"] = split
    return df


# --------------------------------------------------------- placement in time
def place_in_time(syn: pd.DataFrame, cutoffs, t_min=1, t_max=743) -> pd.DataFrame:
    """Train rows go before the validation boundary; probe rows into the test
    period. Episode-relative step offsets are preserved."""
    t_val, t_test = cutoffs
    out = []
    rng = np.random.default_rng(7)
    for (split, ep), grp in syn.groupby(["rt_split", "rt_episode"], sort=False):
        lo, hi = (int(t_min), int(t_val) - 30) if split == "train" else (int(t_test) + 1, int(t_max) - 1)
        base = int(rng.integers(max(lo + 120, 121), max(hi, lo + 121)))
        g = grp.copy()
        g["step"] = np.clip(base + g["step"].astype(int), 1, 743)
        out.append(g)
    return pd.concat(out, ignore_index=True)
