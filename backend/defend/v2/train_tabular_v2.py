"""Superseded by train_v2.py (dataset domains + model registry + improvement
ledger). Kept so older commands keep working: forwards all arguments."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("train_v2.py")), run_name="__main__")
