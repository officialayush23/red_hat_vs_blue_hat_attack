"""
FraudShield v2 -- the closed adaptive loop, one command, any red-team domain.

  round 0  train on real data; score the frozen test period AND the frozen
           red-team probe set (train cells + held-out cells)
  round k  the bandit reads which train cells the current model misses,
           generates a batch weighted toward them, the Blue Team retrains on
           real + all synthetic rounds so far, the registry decides.

Every step is a logged run (tracker.py): red-team init/round runs and training
runs, each with data, hyperparameters, curves, metrics and what changed.

Usage:
  python backend/defend/v2/adaptive_loop.py --domain paysim --rounds 3
  python backend/defend/v2/adaptive_loop.py --domain ibm_aml --rounds 3 --model xgboost
  python backend/defend/v2/adaptive_loop.py --domain ieee_cis --rounds 2 --nrows 150000   # smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import redteam  # noqa: E402

DEFAULT_FS = {"paysim": "no_balance_artifacts", "ibm_aml": "full", "ieee_cis": "full"}


def sh(args):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="paysim", choices=sorted(redteam.MODULES))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--feature-set", default=None)
    ap.add_argument("--model", default="lightgbm")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--probe-per-cell", type=int, default=40)
    ap.add_argument("--fresh", action="store_true", help="regenerate the probe set and reset the bandit")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="passed through to train_v2.py")
    a = ap.parse_args()

    fs = a.feature_set or DEFAULT_FS[a.domain]
    train = [str(HERE / "train_v2.py"), "--domain", a.domain, "--feature-set", fs, "--model", a.model] + a.extra
    if a.nrows:
        train += ["--nrows", str(a.nrows)]
    rt = redteam.get(a.domain)
    rtcmd = [str(HERE / "redteam.py"), "--domain", a.domain]
    if a.fresh or not (rt.dir / "probe.parquet").exists():
        sh(rtcmd + ["init", "--probe-per-cell", str(a.probe_per_cell)])
    start = rt.load_state()["rounds"]
    if start == 0:
        sh(train + ["--augment-rounds", "0", "--note", "adaptive loop round 0: real data only, probes attached"])
    for k in range(start + 1, start + a.rounds + 1):
        sh(rtcmd + ["round", "--budget", str(a.budget)])
        sh(train + ["--augment-rounds", str(k),
                    "--note", f"adaptive loop round {k}: bandit-targeted red-team batch added to training"])


if __name__ == "__main__":
    main()
