"""
FraudShield v2 -- plain-language explanation of WHY a detector misses what it misses.

Deterministic rules over the run's own numbers (no LLM, nothing invented). Each finding
says what was measured and what it implies, so the app can show it under every run:

  threshold problem   the set is ranked well (ROC-AUC high) but recall at the operating
                      threshold is low -> the scores of missed cases sit just under a
                      threshold chosen elsewhere; fix = calibrate on this source / more
                      genuine validation examples, not a new model
  separation problem  ROC-AUC low -> the inputs do not carry the signal; fix = new
                      features or a different detector
  small validation    the threshold was chosen on very few examples -> unstable
  unseen variant      held-out cells caught clearly less than trained cells -> the model
                      memorised variants; fix = red team generates more diverse cells
  weakest cells       the attack variants with the lowest recall, with n
"""

from __future__ import annotations

import numpy as np


def explain(name: str, scores, y, threshold: float, *, roc_auc: float | None = None,
            n_val_pos: int | None = None, n_val_neg: int | None = None, threshold_from: str = "",
            cells: dict | None = None, held_out: list | None = None, segments: dict | None = None) -> dict:
    s = np.asarray(scores, float)
    y = np.asarray(y).astype(int)
    pos = s[y == 1]
    out = {"set": name, "n_fraud": int(len(pos)), "threshold": float(threshold), "findings": []}
    if not len(pos):
        return out
    caught = pos >= threshold
    rec = float(caught.mean())
    out["recall"] = rec
    missed = pos[~caught]
    F = out["findings"]
    F.append({"kind": "summary", "text": f"{name}: {int(caught.sum())} of {len(pos)} attacks caught ({rec:.0%}) at the operating threshold {threshold:.3f}"
                                         + (f" (chosen on {threshold_from})" if threshold_from else "") + "."})
    if len(missed):
        med_m, med_c = float(np.median(missed)), (float(np.median(pos[caught])) if caught.any() else None)
        out["median_score_missed"] = med_m
        if roc_auc is not None and roc_auc >= 0.9 and rec < 0.8:
            F.append({"kind": "threshold", "severity": "high",
                      "text": f"Ranking is good (ROC-AUC {roc_auc:.3f}) but recall is {rec:.0%}: the missed attacks score a median "
                              f"{med_m:.3f}, below the threshold {threshold:.3f}. The scores do separate attacks from genuine cases; what drops "
                              f"them is the operating threshold, which was set for a strict false-alarm rate on validation data"
                              + (f" ({threshold_from})" if threshold_from else "") + ". Fix: calibrate the threshold on more validation "
                              f"examples from this same source, or accept a higher false-alarm rate. A new model is not the fix."})
        elif roc_auc is not None and roc_auc < 0.75:
            F.append({"kind": "separation", "severity": "high",
                      "text": f"The model barely separates these attacks from genuine cases (ROC-AUC {roc_auc:.3f}). The inputs do not "
                              f"carry the signal; a new threshold will not help. Fix: new features or a different detector."})
        elif med_c is not None:
            F.append({"kind": "scores", "text": f"Missed attacks score a median {med_m:.3f}; caught ones {med_c:.3f}."})
    if n_val_pos is not None and (n_val_pos < 30 or (n_val_neg is not None and n_val_neg < 100)):
        F.append({"kind": "small_validation", "severity": "medium",
                  "text": f"The threshold was chosen on only {n_val_pos} attack and {n_val_neg} genuine validation examples, so it is "
                          f"unstable: a few examples move it a lot."})
    if cells:
        held = set(held_out or [])
        hv = [c for c in cells if c in held]
        tv = [c for c in cells if c not in held]

        def pooled(cs):
            n = sum(cells[c]["n"] for c in cs)
            return (sum(cells[c]["recall"] * cells[c]["n"] for c in cs) / n) if n else None
        rh, rt = pooled(hv), pooled(tv)
        if rh is not None and rt is not None and rt - rh > 0.1:
            F.append({"kind": "unseen_variant", "severity": "high",
                      "text": f"Attack variants never seen in training are caught {rh:.0%} vs {rt:.0%} for trained variants: the model "
                              f"learned the variants rather than the attack. Fix: have the red team generate more diverse training cells."})
        worst = sorted(((c, v) for c, v in cells.items() if v["n"] >= 3), key=lambda kv: kv[1]["recall"])[:5]
        weak = [f"{c} ({v['recall']:.0%} of {v['n']}{', held-out' if c in held else ''})" for c, v in worst if v["recall"] < 0.9]
        if weak:
            F.append({"kind": "weakest_cells", "text": "Weakest attack variants: " + "; ".join(weak) + "."})
        out["cells"] = cells
    if segments and not cells:
        hk = [k for k in segments if k.endswith("[held-out]")]
        tk = [k for k in segments if not k.endswith("[held-out]")]
        n_h = sum(segments[k]["n_fraud"] for k in hk); n_t = sum(segments[k]["n_fraud"] for k in tk)
        if n_h and n_t:
            rh = sum(segments[k]["recall"] * segments[k]["n_fraud"] for k in hk) / n_h
            rt = sum(segments[k]["recall"] * segments[k]["n_fraud"] for k in tk) / n_t
            if rt - rh > 0.1:
                F.append({"kind": "unseen_variant", "severity": "high",
                          "text": f"Attack variants never seen in training are caught {rh:.0%} vs {rt:.0%} for trained variants: the "
                                  f"model learned the variants rather than the attack. Fix: have the red team generate more diverse training cells."})
    if segments:
        worst = sorted(((k, v) for k, v in segments.items() if v.get("n_fraud", 0) >= 3), key=lambda kv: kv[1]["recall"])[:5]
        weak = [f"{k} ({v['recall']:.0%} of {v['n_fraud']})" for k, v in worst if v["recall"] < 0.9]
        if weak:
            F.append({"kind": "weakest_segments", "text": "Weakest segments: " + "; ".join(weak) + "."})
    if len(F) == 1 and rec >= 0.95:
        F.append({"kind": "ok", "text": "No systematic miss pattern: recall is high on this set."})
    return out
