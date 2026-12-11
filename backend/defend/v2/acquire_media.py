"""
FraudShield v2 -- download the public datasets for the media detectors into
data/raw/ (gitignored). Every download is logged as a run (kind "acquire").

  asvspoof   ASVspoof 2019 LA, train / dev / eval as parquet with audio  (~7.5 GB)
             Hugging Face: Bisher/ASVspoof_2019_LA -> data/raw/voice/asvspoof2019_la/
  itw        In-the-Wild audio deepfakes (~8.2 GB zip)
             Hugging Face: mueller91/In-The-Wild -> data/raw/voice/in_the_wild/
  faces140k  140k Real and Fake Faces (~4 GB)
             Kaggle: xhlulu/140k-real-and-fake-faces -> data/raw/faces_140k/
  sms_spam   UCI SMS Spam Collection (small)
             Kaggle: uciml/sms-spam-collection-dataset -> data/raw/sms_spam/
  difraud    difraud phishing + sms (small) -- train_text_v2.py fetches it on first use.

The voice and face trainers can also STREAM a sample straight from Hugging Face
(--asvspoof-hf / --hf) without downloading everything first.

Usage:
  python backend/defend/v2/acquire_media.py                    # everything missing
  python backend/defend/v2/acquire_media.py --only asvspoof faces140k
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402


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


from tracker import Run  # noqa: E402

RAW = REPO_ROOT / "data" / "raw"
SETS = {
    "asvspoof": {"hf": "Bisher/ASVspoof_2019_LA", "dest": RAW / "voice" / "asvspoof2019_la", "check": "*.parquet",
                 "patterns": ["data/*.parquet"], "flatten": True},
    "itw": {"hf": "mueller91/In-The-Wild", "dest": RAW / "voice" / "in_the_wild", "check": "meta.csv",
            "patterns": ["release_in_the_wild.zip"], "unzip": True},
    "faces140k": {"kaggle": "xhlulu/140k-real-and-fake-faces", "dest": RAW / "faces_140k", "check": "real-vs-fake"},
    "sms_spam": {"kaggle": "uciml/sms-spam-collection-dataset", "dest": RAW / "sms_spam", "check": "*.csv"},
}


def present(spec) -> bool:
    return spec["dest"].exists() and any(spec["dest"].rglob(spec["check"]))


def get(name, spec, run):
    dest = spec["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    if present(spec):
        print(f"[ok] {name} already in {dest}")
        return
    print(f"[get] {name} -> {dest}")
    if "hf" in spec:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=spec["hf"], repo_type="dataset", local_dir=str(dest),
                          allow_patterns=spec["patterns"])
        if spec.get("flatten"):
            for p in (dest / "data").glob("*.parquet"):
                p.replace(dest / p.name)
        if spec.get("unzip"):
            for z in dest.glob("*.zip"):
                print(f"   unzipping {z.name} (large, takes a while)")
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dest)
                z.unlink()
    else:
        r = subprocess.run([*kaggle_cmd(), "datasets", "download", "-d", spec["kaggle"], "-p", str(dest), "--unzip"])
        if r.returncode != 0:
            raise RuntimeError(f"kaggle download failed for {spec['kaggle']}")
    files = sum(1 for _ in dest.rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    run.change(f"downloaded {name}: {files:,} files, {size / 1e9:.2f} GB into {dest.relative_to(REPO_ROOT)}")
    run.data_source(kind="real", name=name, where=spec.get("hf") or spec.get("kaggle"), files=files, bytes=size,
                    fingerprint=f"{name}:{files}:{size}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(SETS))
    a = ap.parse_args()
    with Run(kind="acquire", domain="media", name="download media datasets", model_family=None) as run:
        run.params(only=a.only or sorted(SETS))
        for name in (a.only or SETS):
            try:
                get(name, SETS[name], run)
            except Exception as e:
                print(f"[fail] {name}: {e}")
                run.note(f"{name} failed: {e}")


if __name__ == "__main__":
    main()
