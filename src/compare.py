"""Main comparison, confidence intervals and results tables (plan 10.3-10.5, 18).

Reads saved predictions (predictions/validation/<E>/predictions_T1.csv and
predictions/phone_test/<E>/predictions_T1.csv — the raw softmax, T=1, so the
numbers recomputed here equal the metrics reported before temperature scaling)
and results/<E>/summary.json, and computes:

  * main table: validation macro-F1, phone-test macro-F1, domain drop per run
  * mean +- std over the 3 seeds per model family
  * domain-drop 95% CI by INDEPENDENT resampling of validation and phone-test
    (5,000 iterations) for every run
  * paired bootstrap 95% CI of phone-test macro-F1 (ResNet-18 minus scratch CNN)
    on the same sampled phone-test indices, per seed
  * per-class phone-test metrics table
  * calibration table (ECE before/after, temperature) and selective table

Writes:
  results/summary.csv / summary.json
  results/domain_drop_ci.csv
  results/paired_bootstrap_ci.csv
  results/tables.md (markdown tables for the report)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .utils import (
    CLASSES,
    domain_drop_bootstrap,
    macro_f1,
    paired_bootstrap_f1,
    read_csv_rows,
    repo_path,
    write_json,
)

N_BOOT = 5000
BOOT_SEED = 5113


def _load_pred(path):
    rows = read_csv_rows(path)
    ids = [r["image_id"] for r in rows]
    y = np.array([CLASSES.index(r["true_label"]) for r in rows], dtype=int)
    p = np.array([CLASSES.index(r["predicted_label"]) for r in rows], dtype=int)
    return ids, y, p


def overall_table(out_root: Path, experiments: list) -> list:
    """One row per experiment: validation + phone metrics and domain drop."""
    rows = []
    for exp in experiments:
        s = json.loads((out_root / "results" / exp / "summary.json").read_text(encoding="utf-8"))
        rows.append({
            "experiment_id": exp,
            "model": s["model"],
            "seed": s["seed"],
            "val_macro_f1": s["validation"]["macro_f1"],
            "val_accuracy": s["validation"]["accuracy"],
            "phone_macro_f1": s["phone_test"]["macro_f1"],
            "phone_accuracy": s["phone_test"]["accuracy"],
            "domain_drop_macro_f1": s["domain_drop"],
            "temperature": s["temperature"],
            "selective_threshold": s["selective_threshold"],
            "val_ece_before": s["validation"]["ece_before"],
            "val_ece_after": s["validation"]["ece_after"],
            "phone_ece_before": s["phone_test"]["ece_before"],
            "phone_ece_after": s["phone_test"]["ece_after"],
            "phone_coverage": s["phone_test"]["selective"]["coverage"],
            "phone_selective_accuracy": s["phone_test"]["selective"]["selective_accuracy"],
            "phone_accepted": s["phone_test"]["selective"]["accepted"],
            "phone_abstained": s["phone_test"]["selective"]["abstained"],
        })
    return rows


def domain_drop_cis(out_root: Path, experiments: list, n_boot: int = N_BOOT) -> list:
    """Independent-resampling 95% CI for validation-minus-phone macro-F1 per run."""
    res = []
    for exp in experiments:
        ids_v, y_v, p_v = _load_pred(out_root / "predictions" / "validation" / exp / "predictions_T1.csv")
        ids_t, y_t, p_t = _load_pred(out_root / "predictions" / "phone_test" / exp / "predictions_T1.csv")
        ci = domain_drop_bootstrap(y_v, p_v, y_t, p_t, n_boot=n_boot, seed=BOOT_SEED)
        s = json.loads((out_root / "results" / exp / "summary.json").read_text(encoding="utf-8"))
        ci.update({"experiment_id": exp, "model": s["model"], "seed": s["seed"]})
        res.append(ci)
    return res


def paired_bootstrap_per_seed(out_root: Path, pairs: list, n_boot: int = N_BOOT) -> list:
    """Paired bootstrap (ResNet-18 minus scratch CNN) on the same phone indices per seed.

    pairs: list of (scratch_experiment, resnet_experiment) expected to share the same seed.
    """
    res = []
    for scratch_exp, resnet_exp in pairs:
        ids_a, y_a, p_a = _load_pred(out_root / "predictions" / "phone_test" / scratch_exp / "predictions_T1.csv")
        ids_b, y_b, p_b = _load_pred(out_root / "predictions" / "phone_test" / resnet_exp / "predictions_T1.csv")
        if ids_a != ids_b:
            raise ValueError(f"phone-test image ids differ between {scratch_exp} and {resnet_exp}")
        ci = paired_bootstrap_f1(y_a, p_a, p_b, n_boot=n_boot, seed=BOOT_SEED)
        sa = json.loads((out_root / "results" / scratch_exp / "summary.json").read_text(encoding="utf-8"))
        sb = json.loads((out_root / "results" / resnet_exp / "summary.json").read_text(encoding="utf-8"))
        ci.update({
            "model_a": "scratch_cnn", "experiment_a": scratch_exp, "seed_a": sa["seed"],
            "model_b": "resnet18", "experiment_b": resnet_exp, "seed_b": sb["seed"],
            "the_same_seed": sa["seed"] == sb["seed"],
        })
        res.append(ci)
    return res


def write_tables(out_root: Path, overall: list, dd: list, paired: list) -> None:
    results_dir = out_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # summary.csv
    with open(results_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(overall[0].keys()))
        w.writeheader()
        w.writerows(overall)
    write_json(results_dir / "summary.json", overall)

    with open(results_dir / "domain_drop_ci.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dd[0].keys()))
        w.writeheader()
        w.writerows(dd)
    with open(results_dir / "paired_bootstrap_ci.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)

    # markdown
    lines = ["# Results tables (generated by src/compare.py)", ""]
    lines.append("## Main model comparison")
    lines.append("")
    lines.append("| Experiment | Model | Seed | Val macro-F1 | Phone macro-F1 | Domain drop |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in overall:
        lines.append(f"| {r['experiment_id']} | {r['model']} | {r['seed']} | {r['val_macro_f1']:.4f} | {r['phone_macro_f1']:.4f} | {r['domain_drop_macro_f1']:+.4f} |")
    lines.append("")

    by_model = {}
    for r in overall:
        by_model.setdefault(r["model"], []).append(r)
    lines.append("### Mean ± std over seeds")
    lines.append("")
    lines.append("| Model | Val macro-F1 (mean ± std) | Phone macro-F1 (mean ± std) | Domain drop (mean ± std) |")
    lines.append("|---|---:|---:|---:|")
    for m, rs in by_model.items():
        def ms(key):
            v = [x[key] for x in rs]
            return f"{statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"
        lines.append(f"| {m} | {ms('val_macro_f1')} | {ms('phone_macro_f1')} | {ms('domain_drop_macro_f1')} |")
    lines.append("")

    lines.append("## Domain-drop 95% CI (independent resampling, {n} iterations)".format(n=dd[0]["n_boot"]))
    lines.append("")
    lines.append("| Experiment | Model | Seed | Point | 95% CI low | 95% CI high |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in dd:
        lines.append(f"| {r['experiment_id']} | {r['model']} | {r['seed']} | {r['point_estimate']:+.4f} | {r['ci_low']:+.4f} | {r['ci_high']:+.4f} |")
    lines.append("")

    lines.append("## Paired bootstrap: ResNet-18 − scratch CNN on phone test ({n} iterations)".format(n=paired[0]["n_boot"]))
    lines.append("")
    lines.append("| Seed | Scratch exp | ResNet exp | Difference | 95% CI low | 95% CI high |")
    lines.append("|---:|---|---|---:|---:|---:|")
    for r in paired:
        lines.append(f"| {r['seed_a']} | {r['experiment_a']} | {r['experiment_b']} | {r['point_estimate']:+.4f} | {r['ci_low']:+.4f} | {r['ci_high']:+.4f} |")
    lines.append("")

    lines.append("## Calibration (ECE, 15 bins)")
    lines.append("")
    lines.append("| Experiment | Model | Seed | Val ECE before | Val ECE after | Phone ECE before | Phone ECE after | Temperature |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in overall:
        lines.append(f"| {r['experiment_id']} | {r['model']} | {r['seed']} | {r['val_ece_before']:.4f} | {r['val_ece_after']:.4f} | {r['phone_ece_before']:.4f} | {r['phone_ece_after']:.4f} | {r['temperature']:.4f} |")
    lines.append("")

    lines.append("## Selective prediction (threshold selected on validation)")
    lines.append("")
    lines.append("| Experiment | Model | Seed | τ | Phone coverage | Phone selective acc | Accepted | Abstained |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in overall:
        lines.append(f"| {r['experiment_id']} | {r['model']} | {r['seed']} | {r['selective_threshold']:.4f} | {r['phone_coverage']:.4f} | {r['phone_selective_accuracy']:.4f} | {r['phone_accepted']} | {r['phone_abstained']} |")
    lines.append("")

    (results_dir / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare runs, bootstrap CIs, tables")
    ap.add_argument("--experiments", nargs="+", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--pairs", nargs="+", default=None,
                    help="scratch:resnet pairs, e.g. E01:E04 E02:E05 E03:E06")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)

    out_root = Path(args.out_root) if args.out_root else repo_path(".")
    exps = args.experiments or [d.name for d in sorted((out_root / "results").iterdir()) if (d / "summary.json").exists()]
    if not exps:
        ap.error("no evaluated experiments found in results/")
    overall = overall_table(out_root, exps)
    dd = domain_drop_cis(out_root, exps, n_boot=args.n_boot)
    pairs = []
    if args.pairs:
        for p in args.pairs:
            a, b = p.split(":")
            pairs.append((a, b))
    else:
        # auto: pair scratch with resnet sharing the same seed
        by_seed = {}
        for r in overall:
            by_seed.setdefault(r["seed"], []).append(r)
        for seed, rs in by_seed.items():
            sc = [r for r in rs if "scratch" in r["model"].lower()]
            rn = [r for r in rs if "resnet" in r["model"].lower()]
            if sc and rn:
                pairs.append((sc[0]["experiment_id"], rn[0]["experiment_id"]))
    paired = paired_bootstrap_per_seed(out_root, pairs, n_boot=args.n_boot) if pairs else []
    if paired:
        write_tables(out_root, overall, dd, paired)
    else:
        # still write non-paired tables
        results_dir = out_root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "tables.md").write_text("(no paired experiments found)\n", encoding="utf-8")
    print(json.dumps({"overall": overall, "domain_drop_ci": dd, "paired": paired}, indent=2, default=str))


if __name__ == "__main__":
    main()
