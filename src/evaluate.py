"""Final phone-test evaluation — DSSC5113 Final Project (Phase 4/5).

Run ONCE per model/seed after ALL training is finished (plan section 17).
For each experiment directory (experiments/<experiment_id>/ containing
best.pt + config.json):

  1. rebuild the model + load best.pt
  2. validation pass (deterministic transform) -> logits, labels
  3. fit temperature T on VALIDATION logits only -> T
  4. validation metrics (macro-F1 etc.), ECE before/after temperature
  5. select selective-prediction threshold tau on VALIDATION only (temperature-scaled)
  6. phone-test pass (same deterministic transform) -> logits, labels
  7. phone-test metrics, ECE before/after (T fitted on validation), coverage/selective
     accuracy at the validation-selected tau, accepted/abstained counts
  8. save predictions CSV (validation + phone_test) and metrics JSON under
     predictions/validation|phone_test/<experiment_id>/
     and results/<experiment_id>/summary.json

Before running it checks that the frozen test manifest matches the files on
disk (sha256) so an accidentally modified test set is caught.

Usage:
    python -m src.evaluate --experiments E01 E02 E03 E04 E05 E06
    python -m src.evaluate --all
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .calibration import calibration_report, fit_temperature
from .dataset import (
    dataset_cfg,
    load_test_manifest,
    make_phone_test_dataset,
    make_val_dataset,
)
from .inference import logits_to_prob, predict_logits, probs_to_predictions, prediction_rows
from .models import build_model
from .selective_prediction import apply_threshold, coverage_curve, select_threshold_validation
from .utils import (
    classification_metrics,
    ensure_dir,
    read_json,
    repo_path,
    write_json,
)

N_BINS = 15


# ---------------------------------------------------------------------------
# Frozen test-set integrity check (plan 17: test manifest matches frozen version)
# ---------------------------------------------------------------------------
def verify_test_manifest(manifest_csv=None, root=None) -> dict:
    manifest_csv = manifest_csv or repo_path("data", "test_manifest.csv")
    root = Path(root) if root else repo_path(".")
    rows = load_test_manifest(manifest_csv)
    missing, mismatched, ok = [], [], 0
    for r in rows:
        p = root / r["relative_path"]
        if not p.exists():
            missing.append(r["relative_path"])
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if r.get("sha256") and h != r["sha256"]:
            mismatched.append(r["relative_path"])
        else:
            ok += 1
    return {
        "manifest_rows": len(rows),
        "ok": ok,
        "missing": missing,
        "sha256_mismatch": mismatched,
        "matches_frozen": (len(missing) == 0 and len(mismatched) == 0),
    }


def _load_experiment(exp_dir: Path):
    """Load best.pt + config.json of an experiment directory."""
    import torch

    ckpt_path = exp_dir / "best.pt"
    cfg_path = exp_dir / "config.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {})
    config = read_json(cfg_path) if cfg_path.exists() else {}
    cfg = dict(config.get("config", {}))
    model_name = meta.get("model_name") or cfg.get("model", "scratch_cnn")
    seed = int(meta.get("seed", config.get("seed", 0)))
    # build the architecture WITHOUT downloading ImageNet weights again: the
    # state dict from best.pt overwrites every parameter anyway.
    build_cfg = dict(cfg)
    if model_name.lower().startswith("resnet"):
        build_cfg["pretrained"] = False
    model = build_model(model_name, build_cfg)
    model.load_state_dict(ckpt["model"])
    return model, {"model_name": model_name, "seed": seed, "epoch": meta.get("epoch"),
                   "val_macro_f1_at_save": meta.get("val_macro_f1"), "ckpt_path": str(ckpt_path),
                   "config": config}


def evaluate_experiment(exp_id: str, experiments_root: Path = None, image_root: str = None,
                        out_root: Path = None, verify_test: bool = True,
                        num_workers: int = 4) -> dict:
    import torch

    experiments_root = Path(experiments_root) if experiments_root else repo_path("experiments")
    out_root = Path(out_root) if out_root else repo_path(".")
    exp_dir = experiments_root / exp_id
    model, info = _load_experiment(exp_dir)

    # dataset config: the run's config.json records dataset_config_path
    # (default configs/dataset.yaml; experiment 2 runs use configs/dataset_v2.yaml)
    ds_cfg_path = (info.get("config") or {}).get("dataset_config_path")
    if ds_cfg_path and not Path(ds_cfg_path).exists():
        ds_cfg_path = None
    dcfg = dataset_cfg(ds_cfg_path)
    # size-limited runs: the experiment's config.json records its data_limit
    # (stratified caps on train/val); apply the VAL cap so validation metrics,
    # temperature and threshold use exactly the validation subset of that run.
    exp_cfg = (info.get("config") or {}).get("config", {}) or {}
    data_limit = exp_cfg.get("data_limit") or {}
    if data_limit.get("max_per_class_val"):
        dcfg["max_per_class_val"] = int(data_limit["max_per_class_val"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_root = image_root or dcfg.get("train_image_root", "/kaggle/input")

    if verify_test:
        v = verify_test_manifest()
        if not v["matches_frozen"]:
            raise RuntimeError(f"test manifest check FAILED: {v}")

    # ---------------- validation ----------------
    val_ds = make_val_dataset(dcfg, image_root=image_root)
    logits_val, meta_val = predict_logits(model, val_ds, batch_size=64, device=device, num_workers=num_workers)
    y_val = np.array([int(m["label"]) for m in meta_val], dtype=int)

    # ---------------- temperature + threshold: VALIDATION ONLY ----------------
    temperature = fit_temperature(logits_val, y_val)
    probs_val = logits_to_prob(logits_val, temperature=temperature)
    pred_val, _ = probs_to_predictions(probs_val)
    sel = select_threshold_validation(probs_val, y_val)
    tau = float(sel["tau"])

    # ---------------- phone test ----------------
    test_ds = make_phone_test_dataset(dcfg)
    logits_test, meta_test = predict_logits(model, test_ds, batch_size=64, device=device, num_workers=num_workers)
    y_test = np.array([int(m["label"]) for m in meta_test], dtype=int)

    probs_test = logits_to_prob(logits_test, temperature=temperature)
    pred_test, conf_test = probs_to_predictions(probs_test)

    # ---------------- metrics ----------------
    metrics_val = classification_metrics(y_val, pred_val)
    metrics_test = classification_metrics(y_test, pred_test)
    cal_val = calibration_report(logits_val, y_val, temperature=temperature, n_bins=N_BINS)
    cal_test = calibration_report(logits_test, y_test, temperature=temperature, n_bins=N_BINS)
    cal_val_before = calibration_report(logits_val, y_val, temperature=1.0, n_bins=N_BINS)
    cal_test_before = calibration_report(logits_test, y_test, temperature=1.0, n_bins=N_BINS)
    sel_val = apply_threshold(probs_val, y_val, tau)
    sel_test = apply_threshold(probs_test, y_test, tau)
    curve_val = coverage_curve(probs_val, y_val)
    curve_test = coverage_curve(probs_test, y_test)

    domain_drop = float(metrics_val["macro_f1"] - metrics_test["macro_f1"])

    # ---------------- save predictions ----------------
    # validation predictions (temperature + tau applied); accepted = max prob >= tau
    val_rows = prediction_rows(meta_val, probs_val, info["model_name"], info["seed"], temperature=temperature)
    for r in val_rows:
        r["accepted"] = str(int(float(r["confidence"]) >= tau))
    # phone-test predictions
    test_rows = prediction_rows(meta_test, probs_test, info["model_name"], info["seed"], temperature=temperature)
    for r in test_rows:
        r["accepted"] = str(int(float(r["confidence"]) >= tau))

    # also save raw (T=1) logits-based probabilities as a separate CSV for ECE-before
    test_raw_rows = prediction_rows(meta_test, logits_to_prob(logits_test, 1.0), info["model_name"], info["seed"], temperature=1.0)
    val_raw_rows = prediction_rows(meta_val, logits_to_prob(logits_val, 1.0), info["model_name"], info["seed"], temperature=1.0)

    base_fields = list(test_rows[0].keys()) if test_rows else []

    def _write(path, rows):
        ensure_dir(Path(path).parent)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=base_fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in base_fields})

    val_dir = out_root / "predictions" / "validation" / exp_id
    test_dir = out_root / "predictions" / "phone_test" / exp_id
    _write(val_dir / "predictions.csv", val_rows)
    _write(test_dir / "predictions.csv", test_rows)
    _write(val_dir / "predictions_T1.csv", val_raw_rows)
    _write(test_dir / "predictions_T1.csv", test_raw_rows)

    summary = {
        "experiment_id": exp_id,
        "model": info["model_name"],
        "seed": info["seed"],
        "checkpoint": info["ckpt_path"],
        "best_epoch": info["epoch"],
        "temperature": temperature,
        "temperature_fitted_on": "validation only",
        "selective_threshold": tau,
        "selective_threshold_selected_on": "validation only",
        "selective_selection": sel,
        "validation": {
            "macro_f1": metrics_val["macro_f1"],
            "accuracy": metrics_val["accuracy"],
            "macro_precision": metrics_val["macro_precision"],
            "macro_recall": metrics_val["macro_recall"],
            "per_class": metrics_val["per_class"],
            "confusion_matrix": metrics_val["confusion_matrix"],
            "num_samples": metrics_val["num_samples"],
            "ece_before": cal_val_before["ece"],
            "ece_after": cal_val["ece"],
            "mean_confidence_before": cal_val_before["mean_confidence"],
            "mean_confidence_after": cal_val["mean_confidence"],
            "reliability_before": cal_val_before["reliability"],
            "reliability_after": cal_val["reliability"],
            "selective": sel_val,
            "coverage_curve": curve_val,
        },
        "phone_test": {
            "macro_f1": metrics_test["macro_f1"],
            "accuracy": metrics_test["accuracy"],
            "macro_precision": metrics_test["macro_precision"],
            "macro_recall": metrics_test["macro_recall"],
            "per_class": metrics_test["per_class"],
            "confusion_matrix": metrics_test["confusion_matrix"],
            "num_samples": metrics_test["num_samples"],
            "ece_before": cal_test_before["ece"],
            "ece_after": cal_test["ece"],
            "mean_confidence_before": cal_test_before["mean_confidence"],
            "mean_confidence_after": cal_test["mean_confidence"],
            "reliability_before": cal_test_before["reliability"],
            "reliability_after": cal_test["reliability"],
            "selective": sel_test,
            "coverage_curve": curve_test,
        },
        "domain_drop": domain_drop,
    }
    write_json(out_root / "results" / exp_id / "summary.json", summary)
    write_json(exp_dir / "eval_summary.json", summary)
    return summary


def evaluate_all(experiments: list, **kwargs) -> dict:
    out = {}
    for exp_id in experiments:
        print(f"[evaluate] {exp_id} ...", flush=True)
        out[exp_id] = evaluate_experiment(exp_id, **kwargs)
        s = out[exp_id]
        print(
            f"[evaluate] {exp_id}: val macro-F1 {s['validation']['macro_f1']:.4f} | "
            f"phone macro-F1 {s['phone_test']['macro_f1']:.4f} | "
            f"domain drop {s['domain_drop']:+.4f} | T={s['temperature']:.4f} | tau={s['selective_threshold']:.4f}",
            flush=True,
        )
    return out


def _discover_experiments(experiments_root: Path):
    exps = []
    for d in sorted(experiments_root.iterdir()):
        if d.is_dir() and (d / "best.pt").exists():
            exps.append(d.name)
    return exps


def main(argv=None):
    ap = argparse.ArgumentParser(description="Final phone-test evaluation (run once)")
    ap.add_argument("--experiments", nargs="*", default=None, help="experiment ids (E01 ...)")
    ap.add_argument("--all", action="store_true", help="all experiments with a best.pt")
    ap.add_argument("--experiments-root", default=None)
    ap.add_argument("--image-root", default=None, help="train/val image root (default /kaggle/input)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-verify-test", action="store_true")
    args = ap.parse_args(argv)

    experiments_root = Path(args.experiments_root) if args.experiments_root else repo_path("experiments")
    exps = args.experiments or (_discover_experiments(experiments_root) if args.all else [])
    if not exps:
        ap.error("give --experiments E01 ... or --all")
    res = evaluate_all(
        exps,
        experiments_root=experiments_root,
        image_root=args.image_root,
        out_root=Path(args.out_root) if args.out_root else None,
        verify_test=not args.no_verify_test,
        num_workers=args.num_workers,
    )
    print(json.dumps({k: {"val_macro_f1": v["validation"]["macro_f1"],
                          "phone_macro_f1": v["phone_test"]["macro_f1"],
                          "domain_drop": v["domain_drop"]} for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()
