"""
FraudShield v2 -- adaptive red team vs the behaviour model (the "RL" loop).

Each round:
  1. the blue team trains the behaviour model on the base set + all adaptive rounds so far
     (train_v2.py --domain behaviour --augment-rounds r); the test period never changes,
     so every round is scored on the same frozen test set and the registry can compare;
  2. the red team reads per-cell recall and mean score on VALIDATION only (never test);
  3. a Thompson-sampling bandit picks the training cells where attacks score lowest
     (Beta posterior over "missed or barely caught"), and the generator writes the next
     round for those cells at a higher evasion level (attacker uses the victim's own device,
     stays in normal hours and amounts, ramps more slowly, adds camouflage history),
     in the TRAINING period only. Held-out cells are never generated for training.
  4. repeat. The report is recall on the held-out cells over rounds: did training on
     harder attacks of OTHER variants generalise to the unseen ones?

  python backend/defend/v2/adaptive_behaviour.py --rounds 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402
import redteam_behaviour as rb  # noqa: E402
from tracker import Run  # noqa: E402

V2 = Path(__file__).resolve().parent
RUNS = REPO_ROOT / "backend" / "defend" / "models" / "v2" / "runs"
STATE = REPO_ROOT / "backend" / "defend" / "models" / "v2" / "redteam_behaviour_state.json"
PLANS = REPO_ROOT / "data" / "generated" / "behaviour_v2"


def latest_run(after: float) -> dict | None:
    best = None
    for p in RUNS.glob("*behaviour*/run.json"):
        if p.stat().st_mtime < after:
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("kind") in ("train", "smoke") and r.get("val_segments") is not None:
            if best is None or r["started_at"] > best["started_at"]:
                best = r
    return best


def split_seg(k: str):
    fam, rest = k.split(" | ", 1)
    held = rest.endswith("[held-out]")
    return fam, rest.replace(" [held-out]", ""), held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=60, help="scenarios per round, spread over the chosen cells")
    ap.add_argument("--cells-per-round", type=int, default=6)
    ap.add_argument("--step", type=float, default=0.25, help="evasion increase for a targeted cell")
    ap.add_argument("--model", default="lightgbm")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    state = {"evasion": {}, "alpha": {}, "beta": {}, "history": []}
    if STATE.exists() and not a.fresh:
        state = json.loads(STATE.read_text())
    start_round = len(state["history"])
    py = sys.executable
    with Run(kind="adaptive", domain="behaviour", name=f"adaptive red team vs behaviour model ({a.rounds} rounds)",
             model_family=a.model) as run:
        run.params(**vars(a))
        for r in range(start_round, start_round + a.rounds + 1):
            # ---- blue team trains on base + rounds 1..r
            t0 = time.time()
            cmd = [py, str(V2 / "train_v2.py"), "--domain", "behaviour", "--model", a.model, "--feature-set", "full"]
            if r > 0:
                cmd += ["--augment-rounds", str(r)]
            print(f"\n=== round {r}: train ({' '.join(cmd[2:])})", flush=True)
            if subprocess.run(cmd).returncode != 0:
                raise RuntimeError(f"training failed in round {r}")
            res = latest_run(t0)
            if res is None:
                raise RuntimeError("could not find the training run")
            test_seg = res.get("metrics", {}).get("segments") or {}
            reg = json.loads((REPO_ROOT / "backend" / "defend" / "models" / "v2" / "registry.json").read_text())
            ver = next((v for v in reg.get("behaviour", {}).get("versions", []) if v.get("run_id") == res["run_id"]), None)
            test_seg = (ver or {}).get("segments") or test_seg
            held = {k: v for k, v in test_seg.items() if k.endswith("[held-out]")}
            n_h = sum(v["n_fraud"] for v in held.values())
            rec_h = sum(v["recall"] * v["n_fraud"] for v in held.values()) / n_h if n_h else None
            pr = (ver or {}).get("test", {}).get("pr_auc")
            state["history"].append({"round": r, "run_id": res["run_id"], "version_id": ver and ver["version_id"],
                                     "test_pr_auc": pr, "held_out_recall": rec_h,
                                     "held_out_cells": {k: v["recall"] for k, v in held.items()}})
            run.curve("held_out_recall", r, rec_h, "test")
            run.curve("pr_auc", r, pr, "test")
            print(f"    round {r}: test PR-AUC {pr}  held-out recall {rec_h}  {({k.split(' | ')[1][:40]: round(v['recall'], 3) for k, v in held.items()})}")
            if r == start_round + a.rounds:
                break
            # ---- red team: posterior update from VALIDATION, then choose the next targets
            val = res["val_segments"]
            for k, v in val.items():
                fam, cell, is_held = split_seg(k)
                if is_held:
                    continue
                key = f"{fam} | {cell}"
                weak = (1 - v["recall"]) * v["n_fraud"] + max(0.0, 0.9 - (v.get("mean_score") or 1.0)) * v["n_fraud"]
                state["alpha"][key] = state["alpha"].get(key, 1.0) + weak
                state["beta"][key] = state["beta"].get(key, 1.0) + max(0.0, v["n_fraud"] - weak)
            cands = [f"{f} | {rb.cell_key(p)}" for f in rb.CELLS for p in rb.all_cells(f)
                     if rb.cell_key(p) not in rb.HELD_OUT.get(f, [])]
            draws = {c: rng.beta(state["alpha"].get(c, 1.0), state["beta"].get(c, 1.0)) for c in cands}
            # every family gets its best-sampled cell first (otherwise the 54 transaction-fraud cells,
            # each with few validation examples, crowd out the other families), then the rest by draw
            chosen = []
            for f in rb.CELLS:
                fc = [c for c in cands if c.startswith(f + " | ")]
                if fc:
                    chosen.append(max(fc, key=draws.get))
            chosen += [c for c in sorted(draws, key=draws.get, reverse=True) if c not in chosen][: max(0, a.cells_per_round - len(chosen))]
            plan = {"round": r + 1, "cells": []}
            for c in chosen:
                fam, cell = c.split(" | ", 1)
                e = min(1.0, state["evasion"].get(c, 0.0) + a.step)
                state["evasion"][c] = e
                plan["cells"].append({"family": fam, "cell": cell, "budget": max(1, a.budget // len(chosen)), "evasion": e,
                                      "posterior_mean_miss": state["alpha"].get(c, 1) / (state["alpha"].get(c, 1) + state["beta"].get(c, 1))})
            plan_path = PLANS / f"plan_round_{r + 1}.json"
            plan_path.write_text(json.dumps(plan, indent=2))
            run.change(f"round {r + 1} targets: " + "; ".join(f"{x['family']} | {x['cell']} (evasion {x['evasion']:.2f})" for x in plan["cells"]))
            print(f"=== round {r + 1}: generate", flush=True)
            if subprocess.run([py, str(V2 / "redteam_behaviour.py"), "--extra-round", str(r + 1), "--plan", str(plan_path)]).returncode != 0:
                raise RuntimeError(f"generation failed in round {r + 1}")
            STATE.write_text(json.dumps(state, indent=2))
        STATE.write_text(json.dumps(state, indent=2))
        hist = state["history"]
        run.set(history=hist)
        run.metrics(held_out_recall_first=hist[0]["held_out_recall"], held_out_recall_last=hist[-1]["held_out_recall"],
                    rounds=len(hist) - 1)
        print("\nheld-out recall by round:", [(h["round"], None if h["held_out_recall"] is None else round(h["held_out_recall"], 3)) for h in hist])


if __name__ == "__main__":
    main()
