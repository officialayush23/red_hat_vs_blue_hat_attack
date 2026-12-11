"""
FraudShield v2 -- shared training/evaluation utilities.

Why v2 exists (diagnosis recorded in docs/RESEARCH_ROADMAP_V2.md, P0):
  * v1 trained ONE model on PaySim + IEEE-CIS merged into a 26-column table,
    keeping only ~4 of IEEE-CIS's ~430 columns.
  * v1 used a random stratified split while velocity / graph features were
    computed over the whole timeline -> optimistic, future-leaking numbers.
  * v1 picked an F1 threshold (~0.98) on uncalibrated scores; thresholds did
    not transfer (phishing FPR 39%, GNN collapse).

v2 rules, enforced here:
  1. One model per domain (paysim, ieee_cis). Never merged.
  2. Chronological train / val / test. Every engineered feature is CAUSAL:
     it only uses rows strictly earlier in time than the row it describes.
  3. Early stopping and calibration use VAL only. TEST is touched once.
  4. Reported metrics are imbalance-aware: PR-AUC, recall at fixed FPR,
     precision/recall at a threshold picked on VAL -- never accuracy.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_V2_DIR = REPO_ROOT / "backend" / "defend" / "models" / "v2"
METRICS_V2_PATH = MODELS_V2_DIR / "metrics_v2.json"
RESULTS_MD = REPO_ROOT / "docs" / "EVALUATION_RESULTS.md"


# ---------------------------------------------------------------- splitting
def chronological_split(n_rows: int, val_frac: float = 0.15, test_frac: float = 0.15):
    """Index arrays for a time-ordered split. Rows must already be sorted by time."""
    n_test = int(n_rows * test_frac)
    n_val = int(n_rows * val_frac)
    n_train = n_rows - n_val - n_test
    idx = np.arange(n_rows)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def time_cutoffs(time_values, real_mask=None, val_frac=0.15, test_frac=0.15):
    """Time boundaries (t_val_start, t_test_start) computed from REAL rows only,
    so adding synthetic rows to training never moves the frozen test set."""
    t = np.asarray(time_values, dtype=np.float64)
    if real_mask is not None:
        t = t[np.asarray(real_mask)]
    return float(np.quantile(t, 1 - val_frac - test_frac)), float(np.quantile(t, 1 - test_frac))


def masks_from_cutoffs(time_values, t_val, t_test, real_mask, adv_mask=None):
    """train = before t_val (real + synthetic-train); val/test = real rows only.
    Adversarial (red-team held-out) rows are excluded from all three and
    evaluated separately."""
    t = np.asarray(time_values, dtype=np.float64)
    real = np.asarray(real_mask, dtype=bool)
    adv = np.zeros(len(t), bool) if adv_mask is None else np.asarray(adv_mask, dtype=bool)
    train = (t < t_val) & ~adv
    val = (t >= t_val) & (t < t_test) & real
    test = (t >= t_test) & real
    return np.where(train)[0], np.where(val)[0], np.where(test)[0], np.where(adv)[0]


def fingerprint_index(idx, y, time_values) -> dict:
    """Identity of a test set that does not depend on row positions (synthetic
    training rows shift positions but never change the real test rows), so the
    registry can refuse to compare models evaluated on different test sets."""
    idx = np.asarray(idx)
    t = np.asarray(time_values)[idx]
    return {"n": int(len(idx)), "n_pos": int(np.asarray(y)[idx].sum()),
            "t_min": float(t.min()) if len(t) else None, "t_max": float(t.max()) if len(t) else None}


# ------------------------------------------------------- causal primitives
def causal_count(keys: pd.Series) -> np.ndarray:
    """How many earlier rows share this key (rows sorted by time)."""
    return keys.groupby(keys, sort=False).cumcount().to_numpy(np.float32)


def causal_sum(keys: pd.Series, values: pd.Series) -> np.ndarray:
    """Sum of `values` over earlier rows with the same key (excludes current row)."""
    cs = values.groupby(keys, sort=False).cumsum()
    return (cs - values).to_numpy(np.float32)


def causal_max(keys: pd.Series, values: pd.Series) -> np.ndarray:
    """Max of `values` over earlier rows with the same key; NaN when none."""
    shifted = values.groupby(keys, sort=False).shift(1)
    return shifted.groupby(keys, sort=False).cummax().to_numpy(np.float32)


def causal_prev(keys: pd.Series, values: pd.Series) -> np.ndarray:
    """Value of `values` on the previous row with the same key; NaN when none."""
    return values.groupby(keys, sort=False).shift(1).to_numpy(np.float32)


def causal_first(keys: pd.Series, values: pd.Series) -> np.ndarray:
    """Value on the FIRST row of this key (known at the current time, since
    the first row is never in the future)."""
    return values.groupby(keys, sort=False).transform("first").to_numpy(np.float32)


def causal_unique_count(keys: pd.Series, other: pd.Series) -> np.ndarray:
    """Number of distinct `other` values seen for this key in earlier rows."""
    pair_first = ~pd.DataFrame({"k": keys.to_numpy(), "o": other.to_numpy()}).duplicated()
    pair_first = pd.Series(pair_first.to_numpy().astype(np.float32), index=keys.index)
    return causal_sum(keys, pair_first)


def safe_ratio(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


# ------------------------------------------------------------- calibration
class IsotonicCalibrator:
    """Monotone map raw score -> calibrated probability, fitted on VAL only."""

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, raw: np.ndarray, y: np.ndarray):
        self.iso.fit(raw, y)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return self.iso.predict(raw)


# ----------------------------------------------------------------- metrics
def threshold_at_fpr(scores: np.ndarray, y: np.ndarray, max_fpr: float) -> float:
    """Smallest threshold whose FPR on (scores, y) is <= max_fpr."""
    neg = np.sort(scores[y == 0])[::-1]
    if len(neg) == 0:
        return 0.5
    k = int(np.floor(max_fpr * len(neg)))
    return float(neg[min(k, len(neg) - 1)]) + 1e-12


def best_f1_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-scores)
    s, t = scores[order], y[order]
    tp = np.cumsum(t)
    fp = np.cumsum(1 - t)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(t.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    return float(s[i])


def confusion_at(scores, y, thr) -> dict:
    pred = scores >= thr
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(threshold=float(thr), precision=precision, recall=recall, f1=f1,
                false_positive_rate=fpr, tp=tp, fp=fp, fn=fn, tn=tn)


def full_report(test_scores, y_test, val_scores, y_val, test_calibrated=None) -> dict:
    """All operating points are picked on VAL and applied unchanged to TEST.
    Ranking metrics and thresholds use the raw score (isotonic calibration
    creates ties that would blur operating points); Brier uses the calibrated
    probability when given."""
    y_test = np.asarray(y_test).astype(int)
    y_val = np.asarray(y_val).astype(int)
    rep = {
        "n_test": int(len(y_test)),
        "n_test_positive": int(y_test.sum()),
        "test_fraud_rate": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "pr_auc": float(average_precision_score(y_test, test_scores)),
        "brier_calibrated": float(brier_score_loss(
            y_test, np.clip(test_calibrated if test_calibrated is not None else test_scores, 0, 1))),
        "pr_auc_random_baseline": float(y_test.mean()),
        "operating_points": {},
    }
    ops = {
        "best_f1_on_val": best_f1_threshold(val_scores, y_val),
        "fpr_1pct_on_val": threshold_at_fpr(val_scores, y_val, 0.01),
        "fpr_0.1pct_on_val": threshold_at_fpr(val_scores, y_val, 0.001),
    }
    for name, thr in ops.items():
        rep["operating_points"][name] = confusion_at(test_scores, y_test, thr)
    return rep


# ----------------------------------------------------------- per-segment
def segment_recall(scores, y, segments, thr) -> dict:
    """Recall and n per segment value at threshold thr (fraud rows only)."""
    out = {}
    seg = np.asarray(segments)
    y = np.asarray(y).astype(int)
    for v in pd.unique(seg[y == 1]):
        m = (seg == v) & (y == 1)
        out[str(v)] = {"n_fraud": int(m.sum()), "recall": float((scores[m] >= thr).mean())}
    return out


def epoch_seconds(s) -> pd.Series:
    """Datetimes -> int64 seconds since 1970, independent of the datetime unit. (pandas 3 parses
    to datetime64[us], so the old `.astype("int64") // 10**9` silently gave thousandths of a
    second: IBM AML's 18 days collapsed into ~25 minutes on 2026-12-11.)"""
    s = pd.to_datetime(s)
    return ((s - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")
