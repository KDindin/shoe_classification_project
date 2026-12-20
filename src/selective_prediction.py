"""Selective prediction (plan section 12).

Rule: accept a prediction if max softmax probability >= tau, otherwise abstain.
  Coverage          = accepted / total
  SelectiveAccuracy = correct accepted / accepted   (0 when nothing accepted)

The operating threshold tau is chosen on VALIDATION data only and then applied
unchanged to the phone-test predictions.  The confidence used is the
temperature-scaled softmax (temperature fitted on validation only, see
calibration.py).

Threshold selection rule (fixed before seeing the test set):
  Choose the smallest threshold tau on a grid of candidate values such that
  validation selective accuracy >= a target `target_accuracy` (default 0.95);
  if no threshold reaches the target, choose the tau with the highest
  validation selective accuracy among thresholds accepting at least
  `min_coverage` of validation samples.  Ties are broken by the higher
  validation coverage.  The curve and the selected point are saved to JSON
  so the choice can be audited.
"""
from __future__ import annotations

import numpy as np


def coverage_selective_accuracy(probs, labels, tau: float) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if len(labels) == 0:
        return {"tau": float(tau), "coverage": 0.0, "selective_accuracy": 0.0,
                "accepted": 0, "abstained": 0, "correct_accepted": 0, "accuracy": 0.0}
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    accepted = conf >= tau
    n = len(labels)
    n_acc = int(accepted.sum())
    correct_acc = int((pred[accepted] == labels[accepted]).sum())
    sel_acc = (correct_acc / n_acc) if n_acc else 0.0
    return {
        "tau": float(tau),
        "coverage": float(n_acc / n),
        "selective_accuracy": float(sel_acc),
        "accepted": n_acc,
        "abstained": int(n - n_acc),
        "correct_accepted": correct_acc,
        "accuracy": float((pred == labels).mean()),
    }


def coverage_curve(probs, labels, taus=None) -> list:
    """Coverage vs selective accuracy curve over a range of thresholds."""
    probs = np.asarray(probs, dtype=np.float64)
    if taus is None:
        taus = np.round(np.linspace(0.05, 0.99, 48), 4)
    return [coverage_selective_accuracy(probs, labels, float(t)) for t in taus]


def select_threshold_validation(
    probs_val,
    labels_val,
    target_accuracy: float = 0.95,
    min_coverage: float = 0.25,
    grid: int = 200,
) -> dict:
    """Choose tau on validation data only (see module docstring for the rule)."""
    probs_val = np.asarray(probs_val, dtype=np.float64)
    labels_val = np.asarray(labels_val, dtype=int)
    conf = probs_val.max(axis=1)
    # candidate thresholds between min and max confidence on validation
    lo = float(conf.min()) if len(conf) else 0.0
    hi = float(conf.max()) if len(conf) else 1.0
    taus = np.unique(np.round(np.linspace(lo, hi, grid), 6))

    rows = [coverage_selective_accuracy(probs_val, labels_val, float(t)) for t in taus]
    # 1) smallest tau whose validation selective accuracy >= target_accuracy
    meets = [r for r in rows if r["selective_accuracy"] >= target_accuracy and r["accepted"] > 0]
    if meets:
        chosen = meets[0]
        reason = f"smallest tau with validation selective accuracy >= {target_accuracy}"
    else:
        # 2) highest validation selective accuracy among tau with coverage >= min_coverage
        eligible = [r for r in rows if r["coverage"] >= min_coverage]
        if not eligible:
            eligible = rows
        eligible_sorted = sorted(
            eligible, key=lambda r: (-r["selective_accuracy"], -r["coverage"], r["tau"])
        )
        chosen = eligible_sorted[0]
        reason = (
            f"no tau reached selective accuracy >= {target_accuracy}; chose highest "
            f"selective accuracy among tau with coverage >= {min_coverage}"
        )

    return {
        "tau": chosen["tau"],
        "reason": reason,
        "target_accuracy": target_accuracy,
        "min_coverage": min_coverage,
        "validation_point": chosen,
        "curve": rows,
        "boundary_rule": "accept if max softmax prob >= tau (inclusive)",
    }


def apply_threshold(probs, labels, tau: float) -> dict:
    """Apply a fixed threshold to (e.g. phone-test) probabilities."""
    return coverage_selective_accuracy(probs, labels, tau)
