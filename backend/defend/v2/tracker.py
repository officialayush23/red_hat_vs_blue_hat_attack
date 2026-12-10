"""
FraudShield v2 -- run tracker. Every training run, evaluation, red-team round
and test (including smoke tests) is a RUN with a complete, inspectable record.

Layout (backend/defend/models/v2/runs/):
  index.jsonl                one summary line per run (appended at start and at finish)
  <run_id>/run.json          the full record (rewritten as the run progresses)
  <run_id>/log.txt           everything the run printed (stdout + stderr)

The record answers, for any run, without re-running it:
  * WHAT DATA     sources (file, size, fingerprint), every split (rows, positives,
                  time range), class balance, per-feature statistics on the training
                  split (mean / std / min / max / null rate, fraud vs legitimate mean),
                  and preview rows from each split (or sample files for media)
  * HOW           model family, every hyperparameter, the exact command line,
                  environment (Python, packages, CPU/GPU, git commit + dirty flag)
  * TRAINING      curves (metric per boosting round / epoch, train and validation)
  * RESULT        metrics, operating points, per-segment and per-attack-type recall
  * CHANGES       what the system changed at runtime (data added, red-team rounds,
                  feature set, parameters) and the diff against the previous run of
                  the same domain + model family
  * OUTCOME       the registry version it produced and the promotion decision
"""

from __future__ import annotations

import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "backend" / "defend" / "models" / "v2" / "runs"
INDEX = RUNS_DIR / "index.jsonl"

PACKAGES = ["numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "transformers",
            "librosa", "fastapi"]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return None if not np.isfinite(f) else f
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


def _git():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return {"commit": sha or None, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


def _env():
    from importlib import metadata
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = metadata.version(p)
        except Exception:
            pass
    gpu = None
    try:
        import torch  # noqa
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.node(),
            "cpu_count": os.cpu_count(), "gpu": gpu, "packages": pk,
            "where": os.environ.get("FRAUDSHIELD_WHERE", "laptop" if os.name == "nt" else "linux")}


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def feature_stats(X: pd.DataFrame, y: np.ndarray, max_cols: int = 400) -> list[dict]:
    """Per-feature statistics on a frame (usually the training split)."""
    out = []
    y = np.asarray(y)
    for c in list(X.columns)[:max_cols]:
        s = pd.to_numeric(X[c], errors="coerce")
        v = s.to_numpy(dtype=np.float64)
        fin = np.isfinite(v)
        row = {"feature": c, "dtype": str(X[c].dtype), "null_rate": float(1 - fin.mean()) if len(v) else None}
        if fin.any():
            vv = v[fin]
            row.update(mean=float(vv.mean()), std=float(vv.std()), min=float(vv.min()),
                       p50=float(np.median(vv)), max=float(vv.max()))
            f1 = fin & (y == 1)
            f0 = fin & (y == 0)
            row["mean_fraud"] = float(v[f1].mean()) if f1.any() else None
            row["mean_legit"] = float(v[f0].mean()) if f0.any() else None
        out.append(row)
    return out


def preview_rows(df: pd.DataFrame, y: np.ndarray, n: int = 12, seed: int = 0) -> dict:
    """A few legitimate and a few fraud rows, columns as-is (first 40 columns)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pick = np.concatenate([rng.choice(pos, min(len(pos), n // 2), replace=False) if len(pos) else [],
                           rng.choice(neg, min(len(neg), n - n // 2), replace=False) if len(neg) else []]).astype(int)
    cols = list(df.columns)[:40]
    sub = df.iloc[pick][cols].copy()
    sub.insert(0, "label", y[pick])
    return {"columns": ["label"] + cols, "rows": _jsonable(sub.astype(object).where(sub.notna(), None).values.tolist()),
            "n_columns_total": int(df.shape[1])}


class Run:
    """Use as a context manager:

        with Run(kind="train", domain="paysim", name="lightgbm / no_balance_artifacts") as run:
            run.params(...); run.data_source(...); run.split(...); run.curve(...); run.metrics(...)
    """

    def __init__(self, kind: str, domain: str, name: str, model_family: str | None = None,
                 tags: list[str] | None = None, capture_output: bool = True):
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{domain}-{uuid.uuid4().hex[:6]}"
        self.dir = RUNS_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._capture = capture_output
        self.rec = {
            "run_id": self.id, "kind": kind, "domain": domain, "name": name, "model_family": model_family,
            "tags": tags or [], "status": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "ended_at": None, "duration_s": None, "command": " ".join([Path(sys.executable).name] + sys.argv),
            "git": _git(), "env": _env(), "params": {}, "data": {"sources": [], "splits": {}, "features": [],
                                                                    "preview": {}, "samples": {}, "notes": []},
            "curves": {}, "metrics": {}, "changes": [], "diff_vs_previous": None, "artifacts": {},
            "version_id": None, "decision": None, "error": None, "notes": [],
        }
        self._t0 = time.time()
        self._last_save = 0.0

    # ----------------------------------------------------------- context
    def __enter__(self):
        if self._capture:
            self._log = open(self.dir / "log.txt", "a", encoding="utf-8", buffering=1)
            self._stdout, self._stderr = sys.stdout, sys.stderr
            sys.stdout = _Tee(self._stdout, self._log)
            sys.stderr = _Tee(self._stderr, self._log)
        print(f"[run] {self.id} · {self.rec['kind']} · {self.rec['domain']} · {self.rec['name']}")
        self.save(force=True)
        with INDEX.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.summary()) + "\n")
        return self

    def __exit__(self, et, ev, tb):
        if et is not None and et is not SystemExit:
            self.rec["status"] = "failed"
            self.rec["error"] = "".join(traceback.format_exception(et, ev, tb))[-4000:]
            print(f"[run] FAILED: {ev}")
        elif self.rec["status"] == "running":
            self.rec["status"] = "succeeded"
        self.rec["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.rec["duration_s"] = round(time.time() - self._t0, 1)
        self._diff_previous()
        self.save(force=True)
        with INDEX.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.summary()) + "\n")
        print(f"[run] {self.id} {self.rec['status']} in {self.rec['duration_s']}s")
        if self._capture:
            sys.stdout, sys.stderr = self._stdout, self._stderr
            self._log.close()
        return False

    # ------------------------------------------------------------ logging
    def params(self, **kw):
        self.rec["params"].update(_jsonable(kw))
        self.save()

    def data_source(self, **kw):
        self.rec["data"]["sources"].append(_jsonable(kw))
        self.save()

    def split(self, name: str, n: int, n_pos: int, **extra):
        self.rec["data"]["splits"][name] = _jsonable(dict(n=n, n_pos=n_pos, pos_rate=(n_pos / n) if n else None, **extra))
        self.save()

    def features(self, stats: list[dict]):
        self.rec["data"]["features"] = _jsonable(stats)
        self.save()

    def preview(self, split: str, payload: dict):
        self.rec["data"]["preview"][split] = _jsonable(payload)
        self.save()

    def samples(self, split: str, items: list[dict]):
        """Media runs: a list of {path, label, ...} actually used."""
        self.rec["data"]["samples"][split] = _jsonable(items)
        self.save()

    def data_note(self, text: str):
        self.rec["data"]["notes"].append(text)
        self.save()

    def curve(self, name: str, step: int, value: float, series: str = "val"):
        c = self.rec["curves"].setdefault(name, {})
        c.setdefault(series, []).append([int(step), None if value is None or not np.isfinite(value) else float(value)])
        self.save()

    def curves_bulk(self, name: str, series: str, values: list[float]):
        self.rec["curves"].setdefault(name, {})[series] = [[i + 1, _jsonable(float(v))] for i, v in enumerate(values)]
        self.save(force=True)

    def metrics(self, **kw):
        self.rec["metrics"].update(_jsonable(kw))
        self.save(force=True)

    def change(self, text: str):
        """Something the SYSTEM changed at runtime (data added, cells targeted, params adapted...)."""
        self.rec["changes"].append({"at": time.strftime("%H:%M:%S"), "text": text})
        print(f"[change] {text}")
        self.save()

    def note(self, text: str):
        self.rec["notes"].append(text)
        self.save()

    def artifact(self, key: str, path):
        self.rec["artifacts"][key] = str(path)
        self.save()

    def outcome(self, version_id: str | None, decision: str | None):
        self.rec["version_id"], self.rec["decision"] = version_id, decision
        self.save(force=True)

    def set(self, **kw):
        self.rec.update(_jsonable(kw))
        self.save()

    # --------------------------------------------------------------- io
    def summary(self) -> dict:
        r = self.rec
        return {k: r.get(k) for k in ("run_id", "kind", "domain", "name", "model_family", "status", "started_at",
                                     "ended_at", "duration_s", "version_id", "decision", "tags")} | {
            "headline": {k: r["metrics"].get(k) for k in ("pr_auc", "roc_auc", "eer", "recall_at_0.1pct_fpr",
                                                          "recall_at_1pct_fpr", "adversarial_recall") if k in r["metrics"]},
            "params_short": {k: r["params"].get(k) for k in list(r["params"])[:6]},
            "n_changes": len(r["changes"])}

    def save(self, force: bool = False):
        now = time.time()
        if not force and now - self._last_save < 2.0:
            return
        self._last_save = now
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(_jsonable(self.rec), indent=1), encoding="utf-8")
        os.replace(tmp, self.dir / "run.json")

    def _diff_previous(self):
        """Diff params / data sources / feature list against the previous finished
        run of the same domain + model family + kind."""
        prev = None
        for r in reversed(list_runs()):
            if (r["run_id"] != self.id and r["domain"] == self.rec["domain"] and r.get("model_family") ==
                    self.rec["model_family"] and r["kind"] == self.rec["kind"] and r["status"] == "succeeded"):
                prev = r
                break
        if not prev:
            return
        try:
            p = json.loads((RUNS_DIR / prev["run_id"] / "run.json").read_text(encoding="utf-8"))
        except Exception:
            return
        a, b = p.get("params", {}), self.rec["params"]
        fa = {f["feature"] for f in p.get("data", {}).get("features", [])}
        fb = {f["feature"] for f in self.rec["data"]["features"]}
        sa = {s.get("fingerprint") or s.get("name") or json.dumps(s, sort_keys=True) for s in p.get("data", {}).get("sources", [])}
        sb = {s.get("fingerprint") or s.get("name") or json.dumps(s, sort_keys=True) for s in self.rec["data"]["sources"]}
        ma, mb = p.get("metrics", {}), self.rec["metrics"]
        self.rec["diff_vs_previous"] = _jsonable({
            "previous_run": prev["run_id"],
            "params_changed": {k: [a.get(k), b.get(k)] for k in set(a) | set(b) if a.get(k) != b.get(k)},
            "features_added": sorted(fb - fa), "features_removed": sorted(fa - fb),
            "sources_added": sorted(sb - sa), "sources_removed": sorted(sa - sb),
            "metrics": {k: [ma.get(k), mb.get(k)] for k in ("pr_auc", "roc_auc", "eer", "recall_at_0.1pct_fpr",
                                                          "recall_at_1pct_fpr", "adversarial_recall")
                        if k in ma or k in mb},
        })


def list_runs() -> list[dict]:
    """Latest summary per run (index.jsonl has a start line and a finish line)."""
    if not INDEX.exists():
        return []
    latest = {}
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                latest[r["run_id"]] = r
            except json.JSONDecodeError:
                pass
    return sorted(latest.values(), key=lambda r: r["started_at"])
