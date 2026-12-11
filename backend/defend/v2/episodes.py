"""
FraudShield v2 -- attack episodes for the replay view.

An episode is one red-team scenario (scenario_id): its events in time order, who paid whom,
on which device and from where, the facts the detector derived (new device, new payee, ...),
and -- when a model scored it -- the blue team's score per step and whether that step was
flagged at the run's operating threshold. Written to runs/<run_id>/episodes.json and served
at /v2/runs/<run_id>/episodes.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def build(events: pd.DataFrame, scores=None, threshold: float | None = None, max_per_cell: int = 6,
          n_legit_customers: int = 12, seed: int = 7) -> list[dict]:
    ev = events.copy()
    if scores is not None:
        ev["score"] = np.asarray(scores, float)
        ev["flagged"] = ev["score"] >= threshold
    rng = np.random.default_rng(seed)
    out = []
    att = ev[ev["scenario_id"].astype(str) != ""]
    # a few scenarios per cell (all cells represented), held-out cells first
    picked = []
    for (fam, cell), g in att.groupby(["family", "cell"], sort=False):
        sids = g["scenario_id"].unique()
        if scores is not None:
            # scenarios with a missed fraud step first, so the replay shows the blue team's failures too
            miss = set(g.loc[(g["is_fraud"] == 1) & (~g["flagged"]), "scenario_id"])
            m_ids = [s for s in sids if s in miss]
            rest = [s for s in sids if s not in miss]
            k_m = min(len(m_ids), max(max_per_cell // 2, max_per_cell - len(rest)))
            chosen = list(rng.choice(m_ids, k_m, replace=False)) if k_m else []
            k_r = min(len(rest), max_per_cell - len(chosen))
            picked += chosen + (list(rng.choice(rest, k_r, replace=False)) if k_r else [])
        else:
            picked += list(rng.choice(sids, min(max_per_cell, len(sids)), replace=False))
    for sid in picked:
        g = att[att["scenario_id"] == sid].sort_values("ts")
        steps = []
        t0 = float(g["ts"].iloc[0])
        for r in g.itertuples(index=False):
            d = r._asdict()
            step = {k: _clean(d.get(k)) for k in ("event_id", "customer_id", "beneficiary_id", "amount", "txn_type", "channel",
                                                   "country", "city", "device_id", "merchant_category", "is_fraud", "victim_leg")}
            step["t_hours"] = round((float(d["ts"]) - t0) / 3600.0, 2)
            step["day"] = int(float(d["ts"]) // 86400)
            step["facts"] = {k[2:]: _clean(v) for k, v in d.items() if k.startswith("f_")}
            if scores is not None:
                step["score"] = _clean(d["score"]); step["flagged"] = bool(d["flagged"])
            steps.append(step)
        fraud_steps = [s for s in steps if s["is_fraud"]]
        first = next((i for i, s in enumerate(steps) if s.get("flagged") and s["is_fraud"]), None)
        out.append({"scenario_id": str(sid), "family": str(g["family"].iloc[0]), "cell": str(g["cell"].iloc[0]),
                    "held_out": bool(g["held_out_cell"].iloc[0]), "n_steps": len(steps), "n_fraud_steps": len(fraud_steps),
                    "scored": scores is not None,
                    "caught": None if scores is None else any(s.get("flagged") for s in fraud_steps),
                    "first_flag_step": first,
                    "fraud_steps_flagged": None if scores is None else sum(bool(s.get("flagged")) for s in fraud_steps),
                    "max_score": None if scores is None else max((s["score"] for s in fraud_steps), default=None),
                    "accounts": sorted({s["customer_id"] for s in steps} | {s["beneficiary_id"] for s in steps}),
                    "steps": steps})
    # genuine customers for contrast (their activity in the same window)
    legit = ev[ev["is_fraud"] == 0]
    custs = legit["customer_id"].drop_duplicates()
    for cid in rng.choice(custs.to_numpy(), min(n_legit_customers, len(custs)), replace=False) if len(custs) else []:
        g = legit[legit["customer_id"] == cid].sort_values("ts").head(12)
        t0 = float(g["ts"].iloc[0])
        steps = []
        for r in g.itertuples(index=False):
            d = r._asdict()
            step = {k: _clean(d.get(k)) for k in ("event_id", "customer_id", "beneficiary_id", "amount", "txn_type", "channel",
                                                   "country", "city", "device_id", "merchant_category", "is_fraud")}
            step["t_hours"] = round((float(d["ts"]) - t0) / 3600.0, 2)
            step["day"] = int(float(d["ts"]) // 86400)
            step["facts"] = {k[2:]: _clean(v) for k, v in d.items() if k.startswith("f_")}
            if scores is not None:
                step["score"] = _clean(d["score"]); step["flagged"] = bool(d["flagged"])
            steps.append(step)
        out.append({"scenario_id": f"genuine:{cid}", "family": "genuine", "cell": "", "held_out": False, "n_steps": len(steps),
                    "n_fraud_steps": 0, "scored": scores is not None,
                    "false_alarms": None if scores is None else sum(bool(s.get("flagged")) for s in steps),
                    "accounts": sorted({s["customer_id"] for s in steps} | {s["beneficiary_id"] for s in steps}), "steps": steps})
    return out


def write_episodes(run, events: pd.DataFrame, scores=None, threshold=None, **kw) -> int:
    eps = build(events, scores, threshold, **kw)
    payload = {"run_id": run.id, "threshold": threshold, "scored": scores is not None, "episodes": eps}
    (run.dir / "episodes.json").write_text(json.dumps(payload, default=str), encoding="utf-8")
    run.set(has_episodes=True, n_episodes=sum(1 for e in eps if e["family"] != "genuine"))
    return sum(1 for e in eps if e["family"] != "genuine")
