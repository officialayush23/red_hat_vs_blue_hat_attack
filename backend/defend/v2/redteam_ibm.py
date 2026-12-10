"""
FraudShield v2 -- red team for IBM AMLworld (money laundering on transfers).

Generates laundering episodes in the RAW HI-Small schema, following the
typologies the AMLworld paper labels (fan-out, fan-in, cycle, scatter-gather,
bipartite), so they pass through the same causal feature builder as real rows.

Cell = typology | amount band | timing | bank mode
  typology  fan_out, fan_in, cycle, scatter_gather, bipartite
  amount    low (<1k), mid (1k-50k), high (>50k)
  timing    burst (all within ~2 hours) | spread (over 2-10 days)
  banks     same (one bank) | cross (accounts spread over banks)
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

NAME = "ibm_aml"
TYPOLOGIES = ["fan_out", "fan_in", "cycle", "scatter_gather", "bipartite"]
AMOUNTS = {"low": (100, 1_000), "mid": (1_000, 50_000), "high": (50_000, 2_000_000)}
TIMINGS = ["burst", "spread"]
BANKS = ["same", "cross"]
ALL_CELLS = ["|".join(c) for c in itertools.product(TYPOLOGIES, AMOUNTS, TIMINGS, BANKS)]
HELD_OUT = {
    "cycle|high|spread|cross",
    "scatter_gather|mid|spread|cross",
    "fan_in|low|spread|same",
    "bipartite|mid|burst|cross",
    "fan_out|high|spread|same",
    "cycle|low|burst|same",
}
TRAIN_CELLS = [c for c in ALL_CELLS if c not in HELD_OUT]
COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Receiving Currency",
        "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
FORMATS = ["ACH", "Wire", "Cheque", "Credit Card", "Cash", "Bitcoin", "Reinvestment"]
CURRENCIES = ["US Dollar", "Euro", "UK Pound", "Yuan", "Rupee"]


class _Gen:
    def __init__(self, seed, prefix):
        self.rng = np.random.default_rng(seed)
        self.prefix = prefix
        self.k = 0

    def acct(self):
        self.k += 1
        return f"{self.prefix}{self.k:07X}"[-9:]

    def bank(self, mode, home):
        return home if mode == "same" else int(self.rng.integers(1, 30000))

    def amount(self, band):
        lo, hi = AMOUNTS[band]
        a = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        return round(a, -2) if self.rng.random() < 0.25 else round(a, 2)

    def offsets(self, timing, n):
        span = 2 * 60 if timing == "burst" else int(self.rng.integers(2, 11)) * 24 * 60
        return np.sort(self.rng.integers(0, span, size=n)) * 60  # seconds


def _tx(t, fb, fa, tb, ta, amt, cur, fmt):
    return {"t_offset": int(t), "From Bank": int(fb), "Account": fa, "To Bank": int(tb), "Account.1": ta,
            "Amount Received": float(amt), "Receiving Currency": cur, "Amount Paid": float(amt),
            "Payment Currency": cur, "Payment Format": fmt, "Is Laundering": 1}


def generate_episode(g: _Gen, cell: str, episode: str) -> list[dict]:
    typ, band, timing, banks = cell.split("|")
    home = int(g.rng.integers(1, 30000))
    cur = CURRENCIES[0] if g.rng.random() < 0.7 else g.rng.choice(CURRENCIES)
    fmt = "ACH" if g.rng.random() < 0.6 else str(g.rng.choice(FORMATS))
    rows = []
    if typ in ("fan_out", "fan_in"):
        hub, hb = g.acct(), home
        k = int(g.rng.integers(4, 12))
        off = g.offsets(timing, k)
        for j in range(k):
            other, ob = g.acct(), g.bank(banks, home)
            amt = g.amount(band)
            rows.append(_tx(off[j], hb, hub, ob, other, amt, cur, fmt) if typ == "fan_out"
                        else _tx(off[j], ob, other, hb, hub, amt, cur, fmt))
    elif typ == "cycle":
        k = int(g.rng.integers(3, 8))
        accts = [(g.acct(), g.bank(banks, home)) for _ in range(k)]
        off = g.offsets(timing, k)
        amt = g.amount(band)
        for j in range(k):
            (a, ab), (b, bb) = accts[j], accts[(j + 1) % k]
            amt = round(amt * g.rng.uniform(0.95, 0.995), 2)  # small "fees" along the loop
            rows.append(_tx(off[j], ab, a, bb, b, amt, cur, fmt))
    elif typ == "scatter_gather":
        src, dst = (g.acct(), home), (g.acct(), g.bank(banks, home))
        k = int(g.rng.integers(3, 9))
        off = g.offsets(timing, 2 * k)
        for j in range(k):
            mid = (g.acct(), g.bank(banks, home))
            amt = g.amount(band)
            rows.append(_tx(off[j], src[1], src[0], mid[1], mid[0], amt, cur, fmt))
            rows.append(_tx(off[k + j], mid[1], mid[0], dst[1], dst[0], round(amt * g.rng.uniform(0.9, 0.99), 2), cur, fmt))
    else:  # bipartite
        a = [(g.acct(), g.bank(banks, home)) for _ in range(int(g.rng.integers(2, 5)))]
        b = [(g.acct(), g.bank(banks, home)) for _ in range(int(g.rng.integers(2, 5)))]
        pairs = [(x, y) for x in a for y in b if g.rng.random() < 0.7] or [(a[0], b[0])]
        off = g.offsets(timing, len(pairs))
        for j, (x, y) in enumerate(pairs):
            rows.append(_tx(off[j], x[1], x[0], y[1], y[0], g.amount(band), cur, fmt))
    for r in rows:
        r["rt_cell"] = cell
        r["rt_episode"] = episode
    return rows


def generate(counts: dict, seed: int, prefix: str, split: str) -> pd.DataFrame:
    g = _Gen(seed, prefix)
    rows = []
    for cell, n in counts.items():
        for e in range(int(n)):
            rows += generate_episode(g, cell, f"{prefix}-{cell}-{e}")
    df = pd.DataFrame(rows)
    df["rt_split"] = split
    return df


def place_in_time(syn: pd.DataFrame, cutoffs, t_min, t_max) -> pd.DataFrame:
    t_val, t_test = cutoffs
    rng = np.random.default_rng(11)
    out = []
    for (split, ep), grp in syn.groupby(["rt_split", "rt_episode"], sort=False):
        lo, hi = (t_min, t_val - 11 * 86400) if split == "train" else (t_test, t_max - 11 * 86400)
        hi = max(hi, lo + 3600)
        base = float(rng.uniform(lo, hi))
        g = grp.copy()
        ts = pd.to_datetime(base + g["t_offset"].astype(float), unit="s")
        g["Timestamp"] = ts.dt.strftime("%Y/%m/%d %H:%M")
        out.append(g.drop(columns=["t_offset"]))
    return pd.concat(out, ignore_index=True)
