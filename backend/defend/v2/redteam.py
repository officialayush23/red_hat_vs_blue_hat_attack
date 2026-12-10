"""
FraudShield v2 -- red-team core shared by every domain.

A domain red team (redteam_paysim.py, redteam_ibm.py, redteam_ieee.py) defines:
  NAME, ALL_CELLS, HELD_OUT, TRAIN_CELLS
  generate(counts: {cell: n_episodes}, seed, prefix, split) -> DataFrame in the
      domain's RAW schema + rt_cell / rt_episode / rt_split columns
  place_in_time(syn, cutoffs, t_min, t_max) -> same frame with real timestamps
      (train rows before the validation boundary, probe rows in the test period)

This module owns everything else: the frozen probe set, the Thompson-sampling
bandit state, round generation, and loading rounds for training.

CLI:
  python backend/defend/v2/redteam.py --domain ibm_aml init
  python backend/defend/v2/redteam.py --domain ibm_aml round --budget 600
  python backend/defend/v2/redteam.py --domain ibm_aml status
Each command is logged as a run (tracker.py, kind "redteam").
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402

MODULES = {"paysim": "redteam_paysim", "ibm_aml": "redteam_ibm", "ieee_cis": "redteam_ieee"}


class Domain:
    def __init__(self, mod):
        self.m = mod
        self.name = mod.NAME
        self.HELD_OUT = set(mod.HELD_OUT)
        self.TRAIN_CELLS = list(mod.TRAIN_CELLS)
        self.ALL_CELLS = list(mod.ALL_CELLS)
        self.dir = REPO_ROOT / "data" / "generated" / "redteam_v2" / self.name
        self.state_path = REPO_ROOT / "backend" / "defend" / "models" / "v2" / f"redteam_{self.name}_state.json"

    # ---------------------------------------------------------------- data
    def generate(self, *a, **k):
        return self.m.generate(*a, **k)

    def place_in_time(self, syn, cutoffs, t_min, t_max):
        return self.m.place_in_time(syn, cutoffs, t_min, t_max)

    def load_rounds(self, n_rounds) -> pd.DataFrame:
        parts = []
        p = self.dir / "probe.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p))
        for k in range(1, int(n_rounds) + 1):
            q = self.dir / f"round_{k}.parquet"
            if q.exists():
                parts.append(pd.read_parquet(q))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # --------------------------------------------------------------- state
    def load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"rounds": 0, "posterior": {c: [1.0, 1.0] for c in self.TRAIN_CELLS}, "history": []}

    def save_state(self, s: dict):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(s, indent=2))

    def update_from_probe(self, per_cell: dict) -> list[str]:
        """Only TRAIN-allowed cells update the policy; held-out cells never do."""
        s = self.load_state()
        for cell, m in per_cell.items():
            if cell in s["posterior"] and m.get("n"):
                miss = (1 - m["recall"]) * m["n"]
                s["posterior"][cell][0] += miss
                s["posterior"][cell][1] += m["n"] - miss
        self.save_state(s)
        worst = sorted(((v[0] / sum(v), c) for c, v in s["posterior"].items()), reverse=True)[:5]
        return ["red-team posterior updated from probe misses; most-missed train cells now: " +
                ", ".join(f"{c} ({p:.0%})" for p, c in worst)]

    def plan_round(self, budget: int, seed: int) -> dict:
        s = self.load_state()
        rng = np.random.default_rng(seed)
        cells = list(s["posterior"])
        draws = np.array([[rng.beta(*s["posterior"][c]) for c in cells] for _ in range(budget)])
        counts = pd.Series(np.argmax(draws, axis=1)).value_counts()
        return {cells[i]: int(n) for i, n in counts.items()}

    # ------------------------------------------------------------ commands
    def init(self, probe_per_cell: int, run=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        probe = self.generate({c: probe_per_cell for c in self.ALL_CELLS}, seed=20261210, prefix="PRB", split="adv")
        probe.to_parquet(self.dir / "probe.parquet", index=False)
        self.save_state({"rounds": 0, "posterior": {c: [1.0, 1.0] for c in self.TRAIN_CELLS}, "history": []})
        msg = (f"probe set: {len(probe):,} rows, {probe['rt_episode'].nunique():,} episodes over {len(self.ALL_CELLS)} "
               f"cells ({len(self.HELD_OUT)} held out) -> {self.dir / 'probe.parquet'}")
        print(msg)
        if run:
            run.change(msg)
            run.metrics(rows=len(probe), episodes=int(probe["rt_episode"].nunique()))
            run.preview("probe rows", _preview(probe))
        return probe

    def round(self, budget: int, run=None):
        s = self.load_state()
        k = s["rounds"] + 1
        plan = self.plan_round(budget, seed=1000 + k)
        df = self.generate(plan, seed=5000 + k, prefix=f"R{k:02d}", split="train")
        df.to_parquet(self.dir / f"round_{k}.parquet", index=False)
        s["rounds"] = k
        s["history"].append({"round": k, "budget": budget, "allocation": plan, "rows": int(len(df))})
        self.save_state(s)
        top = sorted(plan.items(), key=lambda x: -x[1])
        msg = (f"round {k}: generated {len(df):,} rows / {budget} episodes; bandit allocation (top): " +
               ", ".join(f"{c}={n}" for c, n in top[:6]))
        print(msg)
        if run:
            run.change(msg)
            run.params(round=k, budget=budget, allocation=plan)
            run.metrics(rows=len(df), cells_targeted=len(plan))
            run.preview(f"round {k} rows", _preview(df))
            post = {c: v[0] / sum(v) for c, v in s["posterior"].items()}
            run.set(bandit_posterior_before=post)
        return df


def _preview(df: pd.DataFrame, n: int = 15) -> dict:
    sub = df.head(n)
    return {"columns": list(sub.columns)[:40],
            "rows": sub.iloc[:, :40].astype(object).where(sub.iloc[:, :40].notna(), None).values.tolist(),
            "n_columns_total": int(df.shape[1])}


_cache: dict = {}


def get(domain: str) -> Domain:
    if domain not in _cache:
        if domain not in MODULES:
            raise KeyError(f"no red team for domain {domain}")
        _cache[domain] = Domain(importlib.import_module(MODULES[domain]))
    return _cache[domain]


if __name__ == "__main__":
    from tracker import Run
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=sorted(MODULES))
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init"); a.add_argument("--probe-per-cell", type=int, default=40)
    b = sub.add_parser("round"); b.add_argument("--budget", type=int, default=600)
    sub.add_parser("status")
    args = ap.parse_args()
    d = get(args.domain)
    if args.cmd == "status":
        s = d.load_state()
        print(json.dumps({"rounds": s["rounds"], "history": s["history"][-3:]}, indent=2))
    else:
        with Run(kind="redteam", domain=args.domain, name=f"red team {args.cmd}", model_family="bandit") as run:
            run.params(command=args.cmd, **({"probe_per_cell": args.probe_per_cell} if args.cmd == "init" else {"budget": args.budget}),
                       n_cells=len(d.ALL_CELLS), held_out=sorted(d.HELD_OUT))
            (d.init(args.probe_per_cell, run) if args.cmd == "init" else d.round(args.budget, run))
