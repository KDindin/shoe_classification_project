"""Calibration (plan section 11): ECE, reliability diagram data, temperature scaling.

Binning rule (fixed for every comparison):
  - B = 15 equally spaced bins on the confidence (max softmax probability) axis
  - bin edges: [0.0, 1/15, 2/15, ..., 1.0]
  - boundary rule: a confidence c is assigned to bin b = floor(c * B), clipped
    to [0, B-1]; a value c == 1.0 falls in the last bin (bins are [lo, hi)
    for b < B-1 and [lo, hi] for the last bin).
  - ECE = sum_b (|S_b| / N) * |acc(S_b) - conf(S_b)|

Temperature scaling: p = softmax(z / T) with ONE positive scalar T fitted on
VALIDATION data only (plan 11.3).  The phone-test labels are never used to fit
T — the fitted T is only applied to phone-test logits for reporting ECE before
and after scaling.
"""
from __future__ import annotations

import numpy as np

DEFAULT_N_BINS = 15


def reliability_bins(probs, labels, n_bins: int = DEFAULT_N_BINS) -> dict:
    """Return per-bin (count, avg confidence, accuracy) and ECE for max-prob confidence."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.floor(conf * n_bins).astype(int), 0, n_bins - 1)

    counts = np.zeros(n_bins, dtype=int)
    conf_sum = np.zeros(n_bins, dtype=np.float64)
    acc_sum = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = bins == b
        counts[b] = int(mask.sum())
        if counts[b]:
            conf_sum[b] = conf[mask].sum()
            acc_sum[b] = correct[mask].sum()

    avg_conf = np.divide(conf_sum, counts, out=np.zeros(n_bins), where=counts > 0)
    acc = np.divide(acc_sum, counts, out=np.zeros(n_bins), where=counts > 0)
    n = len(conf)
    ece = float(((counts / n) * np.abs(acc - avg_conf)).sum()) if n else 0.0

    return {
        "n_bins": int(n_bins),
        "edges": edges.tolist(),
        "counts": counts.tolist(),
        "avg_confidence": avg_conf.tolist(),
        "accuracy": acc.tolist(),
        "ece": ece,
        "n": int(n),
        "boundary_rule": "bin = clip(floor(conf * B), 0, B-1); conf == 1.0 in last bin",
    }


def fit_temperature(logits, labels, max_iter: int = 200) -> float:
    """Fit one positive temperature T minimising NLL of softmax(z/T) on the given data.

    MUST be called with VALIDATION logits/labels only (plan 11.3).
    Optimises log(T) with L-BFGS (scipy) — the objective is convex in 1/T.
    Returns T > 0 (Python float).
    """
    from scipy.optimize import minimize

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(z) == 0:
        return 1.0

    def nll(log_t):
        t = np.exp(np.clip(log_t[0], -6.0, 6.0))
        zt = z / t
        zt = zt - zt.max(axis=1, keepdims=True)
        log_p = zt - np.log(np.exp(zt).sum(axis=1, keepdims=True))
        return float(-log_p[np.arange(len(y)), y].mean())

    res = minimize(nll, x0=np.zeros(1), method="L-BFGS-B", options={"maxiter": max_iter})
    t = float(np.exp(np.clip(res.x[0], -6.0, 6.0)))
    return t


def calibration_report(logits, labels, temperature: float = 1.0, n_bins: int = DEFAULT_N_BINS) -> dict:
    """ECE + reliability bins for softmax(logits / temperature)."""
    from .inference import logits_to_prob

    probs = logits_to_prob(logits, temperature=temperature)
    bins = reliability_bins(probs, labels, n_bins=n_bins)
    pred = probs.argmax(axis=1)
    acc = float((pred == np.asarray(labels)).mean()) if len(labels) else 0.0
    return {
        "temperature": float(temperature),
        "ece": bins["ece"],
        "accuracy": acc,
        "mean_confidence": float(probs.max(axis=1).mean()) if len(probs) else 0.0,
        "reliability": bins,
    }
