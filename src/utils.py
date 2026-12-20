"""Shared utilities for the shoe-classification project (DSSC5113).

Kept deliberately small and dependency-light:
  - fixed class order
  - seed handling (Python, NumPy, PyTorch, CUDA) + deterministic flags
  - config IO (YAML/JSON)
  - environment / reproducibility record
  - metrics: accuracy, macro-F1, macro precision/recall, per-class table,
    confusion matrix
  - bootstrap confidence intervals:
      * paired bootstrap (ResNet-18 vs scratch CNN on the phone test)
      * independent domain-drop bootstrap (validation minus phone test)
"""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Fixed class order — used EVERYWHERE (reports, predictions, confusion matrix)
# ---------------------------------------------------------------------------
CLASSES = [
    "ballet_flat",
    "boat_shoe",
    "boot",
    "brogue",
    "clog",
    "sandal",
    "sneaker",
]
LABEL_MAP = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch and CUDA; enable deterministic algorithms.

    Note: torch.use_deterministic_algorithms(True) may raise for some ops
    (e.g. certain CUDA reductions); the flag is recorded in env_*.json so the
    reproducibility record states whether deterministic mode was enabled.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - data-only scripts
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        # cuBLAS workspace requirement for deterministic matmuls on CUDA
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Paths / IO
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(*parts: str) -> Path:
    """Resolve a path relative to the repository root."""
    return REPO_ROOT.joinpath(*parts)


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_rows(path) -> list:
    """Read a CSV into a list of dicts (utf-8-sig tolerates a BOM)."""
    import csv

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Environment record (plan 9.4)
# ---------------------------------------------------------------------------
def collect_env() -> dict:
    """Return a dict with python / torch / CUDA / GPU / package versions."""
    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": platform.node(),
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["cuda_version"] = torch.version.cuda if torch.cuda.is_available() else None
        env["cudnn_version"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
        env["deterministic_mode"] = "torch.use_deterministic_algorithms(warn_only=True); cudnn.deterministic=True"
    except Exception as e:  # pragma: no cover
        env["torch"] = f"unavailable ({e})"
    try:
        import torchvision

        env["torchvision"] = torchvision.__version__
    except Exception:
        env["torchvision"] = None
    try:
        import numpy as _np
        import PIL as _pil

        env["numpy"] = _np.__version__
        env["pillow"] = _pil.__version__
    except Exception:
        pass
    try:
        import sklearn

        env["scikit_learn"] = sklearn.__version__
    except Exception:
        pass
    # exact pip freeze for pinning requirements.txt later
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60
        )
        env["pip_freeze"] = out.stdout.splitlines()
    except Exception:
        env["pip_freeze"] = []
    return env


# ---------------------------------------------------------------------------
# Metrics (plan 10.1 / 10.2)
# ---------------------------------------------------------------------------
def _confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES) -> np.ndarray:
    """Row = true class, column = predicted class (vectorised, no sklearn dependency)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    flat = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes)
    return flat.reshape(num_classes, num_classes).astype(np.int64)


def classification_metrics(y_true, y_pred, class_names=None) -> dict:
    """Accuracy, macro-F1, macro precision/recall, per-class table, confusion matrix.

    macro-F1 = mean over the 7 classes of 2*P*R/(P+R) (0 when P+R == 0).
    """
    class_names = class_names or CLASSES
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = _confusion_matrix(y_true, y_pred, len(class_names))

    per_class = []
    f1s, precs, recs = [], [], []
    for c, name in enumerate(class_names):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class.append(
            {
                "class": name,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
        f1s.append(f1)
        precs.append(precision)
        recs.append(recall)

    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true)),
    }


def f1_per_class(y_true, y_pred, n_classes=NUM_CLASSES) -> np.ndarray:
    cm = _confusion_matrix(y_true, y_pred, n_classes).astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
        r = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
        out = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    return out.astype(np.float64)


def macro_f1(y_true, y_pred, n_classes=NUM_CLASSES) -> float:
    return float(f1_per_class(y_true, y_pred, n_classes).mean())


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals (plan 10.4 / 10.5)
# ---------------------------------------------------------------------------
def paired_bootstrap_f1(
    y_true,
    pred_a,
    pred_b,
    n_boot: int = 5000,
    seed: int = 5113,
    n_classes: int = NUM_CLASSES,
) -> dict:
    """Paired bootstrap of macro-F1(b) - macro-F1(a) on the SAME image indices.

    Used for: ResNet-18 (b) minus scratch CNN (a) on the same phone-test set.
    Each iteration samples test-image indices with replacement and evaluates
    both models on the same sampled indices.
    Returns point estimate, 95% percentile CI (2.5, 97.5), n_boot and seed.
    """
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    point = macro_f1(y_true, pred_b, n_classes) - macro_f1(y_true, pred_a, n_classes)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ta, tb, tt = pred_a[idx], pred_b[idx], y_true[idx]
        diffs[i] = macro_f1(tt, tb, n_classes) - macro_f1(tt, ta, n_classes)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "point_estimate": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resampling": "paired over the same sampled phone-test image indices",
    }


def domain_drop_bootstrap(
    y_val,
    pred_val,
    y_test,
    pred_test,
    n_boot: int = 5000,
    seed: int = 5113,
    n_classes: int = NUM_CLASSES,
) -> dict:
    """Independent-resampling bootstrap of macro-F1(val) - macro-F1(phone test).

    Validation and phone-test sets are resampled INDEPENDENTLY with
    replacement (plan 10.5) — NOT a paired bootstrap.
    """
    y_val = np.asarray(y_val, dtype=int)
    pred_val = np.asarray(pred_val, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    pred_test = np.asarray(pred_test, dtype=int)
    rng = np.random.default_rng(seed)

    point = macro_f1(y_val, pred_val, n_classes) - macro_f1(y_test, pred_test, n_classes)
    nv, nt = len(y_val), len(y_test)
    drops = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        iv = rng.integers(0, nv, size=nv)
        it = rng.integers(0, nt, size=nt)
        drops[i] = macro_f1(y_val[iv], pred_val[iv], n_classes) - macro_f1(
            y_test[it], pred_test[it], n_classes
        )

    lo, hi = np.percentile(drops, [2.5, 97.5])
    return {
        "point_estimate": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resampling": "independent resampling of validation and phone-test sets",
    }
