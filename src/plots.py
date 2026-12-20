"""Figures for the report / presentation (plan 14 artifacts).

Reads the saved artifacts (history.json, summary.json, predictions CSVs) and
writes PNG + CSV data into reports/figures/.  Nothing here touches training or
the test labels beyond recomputing metrics from saved predictions.

Usage:
    python -m src.plots --experiments E01 E02 E03 E04 E05 E06
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .utils import CLASSES, read_csv_rows, repo_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_BINS = 15


def _summary(out_root: Path, exp: str) -> dict:
    return json.loads((out_root / "results" / exp / "summary.json").read_text(encoding="utf-8"))


def plot_training_curves(out_root: Path, exp: str, fig_dir: Path):
    hist = json.loads((out_root / "experiments" / exp / "history.json").read_text(encoding="utf-8"))
    ep = [h["epoch"] for h in hist]
    tr = [h["train_loss"] for h in hist]
    va = [h["val_loss"] for h in hist]
    f1 = [h["val_macro_f1"] for h in hist]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, tr, label="train loss", marker="o", ms=3)
    ax[0].plot(ep, va, label="val loss", marker="o", ms=3)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, f1, color="C2", marker="o", ms=3, label="val macro-F1")
    best_idx = int(np.argmax(f1))
    ax[1].scatter([ep[best_idx]], [f1[best_idx]], color="red", zorder=5, label=f"best (ep {ep[best_idx]}, {f1[best_idx]:.3f})")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation macro-F1"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.suptitle(f"{exp}: training curves")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{exp}_training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(cm, title: str, path: Path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right"); ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = cm[i, j]
            if v:
                ax.text(j, i, str(int(v)), ha="center", va="center", color="black" if v < cm.max() / 2 else "white", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(reliab: dict, title: str, path: Path):
    conf = np.array(reliab["avg_confidence"]); acc = np.array(reliab["accuracy"]); counts = np.array(reliab["counts"])
    edges = np.array(reliab["edges"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    mask = counts > 0
    ax.bar((edges[:-1] + edges[1:]) / 2, acc, width=1.0 / N_BINS * 0.9, alpha=0.4, label="accuracy", edgecolor="black")
    ax.plot((edges[:-1] + edges[1:]) / 2, np.where(mask, conf, np.nan), "o-", color="C3", label="avg confidence")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title)
    ax.legend(); ax.grid(alpha=.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_coverage_curve(curve: dict, title: str, path: Path):
    # curve is summary's validation "coverage_curve" list
    taus = [c["tau"] for c in curve]; cov = [c["coverage"] for c in curve]; acc = [c["selective_accuracy"] for c in curve]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(taus, cov, marker="o", ms=3, label="coverage")
    ax.plot(taus, acc, marker="o", ms=3, label="selective accuracy")
    ax.set_xlabel("threshold τ"); ax.set_ylabel("value"); ax.set_title(title)
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_class_distribution(fig_dir: Path):
    rows = read_csv_rows(repo_path("data", "train.csv"))
    vrows = read_csv_rows(repo_path("data", "val.csv"))
    import collections

    ct = collections.Counter(r["project_class"] for r in rows)
    cv = collections.Counter(r["project_class"] for r in vrows)
    x = np.arange(len(CLASSES)); w = 0.4
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, [ct[c] for c in CLASSES], width=w, label="train")
    ax.bar(x + w / 2, [cv[c] for c in CLASSES], width=w, label="val")
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_ylabel("images"); ax.set_title("Class distribution (final split)")
    ax.legend(); fig.tight_layout()
    fig.savefig(fig_dir / "class_distribution.png", dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args(argv)
    out_root = Path(args.out_root) if args.out_root else repo_path(".")
    fig_dir = out_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_class_distribution(fig_dir)
    for exp in args.experiments:
        s = _summary(out_root, exp)
        plot_training_curves(out_root, exp, fig_dir)
        plot_confusion(s["phone_test"]["confusion_matrix"], f"{exp} phone-test confusion", fig_dir / f"{exp}_confusion_phone.png")
        plot_confusion(s["validation"]["confusion_matrix"], f"{exp} validation confusion", fig_dir / f"{exp}_confusion_val.png")
        plot_reliability(s["phone_test"]["reliability_before"], f"{exp} phone reliability (before T)", fig_dir / f"{exp}_reliability_phone_before.png")
        plot_reliability(s["phone_test"]["reliability_after"], f"{exp} phone reliability (after T)", fig_dir / f"{exp}_reliability_phone_after.png")
        plot_reliability(s["validation"]["reliability_after"], f"{exp} validation reliability (after T)", fig_dir / f"{exp}_reliability_val_after.png")
        plot_coverage_curve(s["validation"]["coverage_curve"], f"{exp} validation coverage curve", fig_dir / f"{exp}_coverage_val.png")
        plot_coverage_curve(s["phone_test"]["coverage_curve"], f"{exp} phone coverage curve", fig_dir / f"{exp}_coverage_phone.png")
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
