"""
FraudShield v2 -- download every research dataset into data/raw/<domain>/.

Usage (repo root, .venv active, Kaggle token already set up -- see
docs/TRAINING_SETUP.md section 5):
    python backend/defend/v2/acquire_v2.py                 # everything missing
    python backend/defend/v2/acquire_v2.py --only baf elliptic

Sizes (approx, unzipped): PaySim 470 MB, IEEE-CIS 1.4 GB (already present),
ULB 150 MB, BAF Base ~200 MB (the full variant set is ~1.2 GB; only Base.csv is
used), Elliptic 700 MB, IBM AML HI-Small ~480 MB (the full archive also has
LI-/HI-Medium/Large; this downloads only the HI-Small files).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"

DATASETS = {
    "paysim": {"kind": "dataset", "slug": "ealaxi/paysim1", "check": "PS_*.csv"},
    "ieee_cis": {"kind": "competition", "slug": "ieee-fraud-detection", "check": "train_transaction.csv"},
    "ulb_card": {"kind": "dataset", "slug": "mlg-ulb/creditcardfraud", "check": "creditcard.csv"},
    "baf": {"kind": "dataset", "slug": "sgpjesus/bank-account-fraud-dataset-neurips-2022",
            "check": "Base.csv", "files": ["Base.csv"]},
    "elliptic": {"kind": "dataset", "slug": "ellipticco/elliptic-data-set", "check": "elliptic_txs_features.csv"},
    "ibm_aml": {"kind": "dataset", "slug": "ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
                "check": "HI-Small_Trans.csv", "files": ["HI-Small_Trans.csv", "HI-Small_Patterns.txt"]},
}


def kaggle_cmd() -> list[str]:
    """The kaggle CLI of THIS Python. The setup script runs the venv's python.exe without
    activating the venv, so a bare "kaggle" is not on PATH ([WinError 2] on 2026-12-11)."""
    import shutil
    from pathlib import Path as _P
    exe = _P(sys.executable).parent
    for c in (exe / "kaggle.exe", exe / "Scripts" / "kaggle.exe", exe / "kaggle"):
        if c.is_file():
            return [str(c)]
    w = shutil.which("kaggle")
    return [w] if w else [sys.executable, "-m", "kaggle"]


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(cmd)}")


def unzip_all(target: Path):
    for z in target.glob("*.zip"):
        print(f"  unzipping {z.name}")
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                info.filename = info.filename.replace("\\", "/")  # Windows-written zips
                zf.extract(info, target)
        z.unlink()


def acquire(name: str, spec: dict):
    target = RAW / name
    target.mkdir(parents=True, exist_ok=True)
    if list(target.rglob(spec["check"])):
        print(f"[ok] {name}: already present")
        return
    print(f"[get] {name}: {spec['slug']}")
    if spec["kind"] == "competition":
        run([*kaggle_cmd(), "competitions", "download", "-c", spec["slug"], "-p", str(target)])
    elif spec.get("files"):
        for f in spec["files"]:
            run([*kaggle_cmd(), "datasets", "download", "-d", spec["slug"], "-f", f, "-p", str(target)])
    else:
        run([*kaggle_cmd(), "datasets", "download", "-d", spec["slug"], "-p", str(target)])
    unzip_all(target)
    if not list(target.rglob(spec["check"])):
        print(f"[warn] {name}: {spec['check']} not found after download -- check {target}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(DATASETS))
    a = ap.parse_args()
    failed = []
    for name in (a.only or DATASETS):
        try:
            acquire(name, DATASETS[name])
        except (RuntimeError, OSError) as e:   # keep going: one missing dataset must not block the rest
            failed.append(name)
            print(f"[fail] {name}: {e}. For competitions, accept the rules on kaggle.com first.",
                  file=sys.stderr)
    if failed:
        print(f"[summary] failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
