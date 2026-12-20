"""Failure-analysis gallery for the phone test (plan section 13).

Reads ONLY saved artifacts of one evaluated experiment:
  results/<exp>/summary.json                  (temperature, selective threshold)
  predictions/phone_test/<exp>/predictions.csv   (temperature + tau applied)
  data/test_manifest.csv                      (image_id -> relative_path)
  labeled_test_set/                           (the frozen phone photos)

and writes
  reports/failure_gallery.csv             one row per displayed error
  reports/figures/failure_gallery.png     contact sheet, one row per cause group

How an error is assigned to a cause (one group per error):
  - a visual category for every error is stored in reports/failure_gallery_notes.csv
    (image_id -> cause, note) and was assigned by looking at the photos;
  - the group "src2_only_class" (true class boot or sandal) is forced: those two
    classes came only from the tiny src2 thumbnails in experiment 1;
  - all other errors take the visual category from the notes file:
      look_alike            confusable shape / colour / trim of another class
      cluttered_scene       rack or several shoes in the frame
      camera_angle_partial  other class, unusual angle or partly out of view
      small_in_frame        other class, the shoe is small in the frame
      other                 other class, no clear visual cause
  - errors without a visual note fall back to the rule: "look_alike" when the
    predicted class is a confusable partner of the true class, "other" otherwise.

Usage:
    python -m src.failure_gallery --experiment E04
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .utils import read_csv_rows, repo_path

CAUSE_ORDER = [
    "src2_only_class",
    "look_alike",
    "cluttered_scene",
    "camera_angle_partial",
    "small_in_frame",
    "other",
]
CAUSE_TITLE = {
    "src2_only_class": "boot / sandal - the two classes that came only from tiny src2 thumbnails (exp. 1)",
    "look_alike": "look-alike class - same shape / colour / trim as the predicted class",
    "cluttered_scene": "cluttered scene - rack or several shoes in the frame",
    "camera_angle_partial": "other class - unusual camera angle or partly out of view",
    "small_in_frame": "other class - shoe small in the frame",
    "other": "other class - no single clear visual cause",
}
SRC2_ONLY = {"boot", "sandal"}
LOOK_ALIKE = {
    "ballet_flat": {"clog", "sneaker"},
    "brogue": {"boat_shoe"},
    "boat_shoe": {"brogue", "clog"},
    "sneaker": {"boat_shoe", "clog"},
}
VISUAL_CAUSES = set(CAUSE_ORDER) - {"src2_only_class"}


def load_predictions(path: Path):
    out = []
    for r in read_csv_rows(path):
        out.append({
            "image_id": r["image_id"],
            "true_label": r["true_label"],
            "predicted_label": r["predicted_label"],
            "confidence": float(r["confidence"]),
            "accepted": int(r["accepted"]),
        })
    return out


def classify_error(pred, notes: dict):
    """Cause key + short note for one error."""
    true_c, pred_c = pred["true_label"], pred["predicted_label"]
    n = notes.get(pred["image_id"], {})
    note = n.get("note", "").strip()
    vcause = n.get("cause", "").strip()

    if true_c in SRC2_ONLY:
        cause = "src2_only_class"
        if not note:
            note = f"{true_c} -> {pred_c}"
    elif vcause in VISUAL_CAUSES:
        cause = vcause
    elif pred_c in LOOK_ALIKE.get(true_c, set()):
        cause = "look_alike"
    else:
        cause = "other"
    if not note:
        note = f"{true_c} -> {pred_c}"
    return cause, note


def build_rows(preds, notes: dict):
    rows = []
    for p in preds:
        if p["true_label"] == p["predicted_label"]:
            continue
        cause, note = classify_error(p, notes)
        rows.append({
            "image_id": p["image_id"],
            "true_class": p["true_label"],
            "predicted_class": p["predicted_label"],
            "confidence": round(p["confidence"], 4),
            "selective": "accepted" if p["accepted"] else "abstained",
            "cause": cause,
            "note": note,
        })
    return rows


def make_sheet(rows, rel_path: dict, root: Path, out_png: Path, title: str,
               per_group: int = 6, thumb_w: int = 250) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    by = defaultdict(list)
    for r in rows:
        by[r["cause"]].append(r)
    groups = [g for g in CAUSE_ORDER if by.get(g)]
    for g in groups:
        by[g].sort(key=lambda r: (-r["confidence"], r["image_id"]))
    ncols = min(per_group, max(len(by[g]) for g in groups))
    thumb_h = round(thumb_w * 1848 / 4000)          # phone aspect 2.16 : 1
    row_in = thumb_h / 100.0
    head_in = 0.34
    gapt_in = 0.30
    top_in = 0.50
    fig_w = ncols * (thumb_w / 100.0 + 0.12) + 0.15
    fig_h = top_in + len(groups) * (head_in + row_in + gapt_in) + 0.10

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.text(0.01, 1 - 0.18 / fig_h, title, fontsize=10, fontweight="bold", va="top")
    y = top_in
    for g in groups:
        fig.text(0.005, 1 - (y + 0.02) / fig_h,
                 f"{CAUSE_TITLE[g]}  -  {len(by[g])} error{'s' if len(by[g]) != 1 else ''}",
                 fontsize=8.6, fontweight="bold", va="top")
        y_img = y + head_in
        for ci in range(ncols):
            if ci >= len(by[g]):
                break
            r = by[g][ci]
            left = (0.005 + ci * (thumb_w / 100.0 + 0.12)) / fig_w
            bottom = 1 - (y_img + row_in) / fig_h
            ax = fig.add_axes([left, bottom, (thumb_w / 100.0) / fig_w, row_in / fig_h])
            im = Image.open(root / rel_path[r["image_id"]]).convert("RGB").resize((thumb_w, thumb_h))
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#999999")
            ax.set_xlabel(f"{r['image_id']}  {r['true_class']} -> {r['predicted_class']}  "
                          f"conf {r['confidence']:.2f} ({r['selective']})",
                          fontsize=7.4, labelpad=2)
        y = y_img + row_in + gapt_in
    fig.savefig(out_png, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Failure-analysis gallery from saved phone-test predictions")
    ap.add_argument("--experiment", default="E04", help="evaluated experiment id (default E04)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--notes", default=None,
                    help="visual notes CSV (image_id,cause,note); default reports/failure_gallery_notes.csv")
    ap.add_argument("--per-group", type=int, default=6)
    args = ap.parse_args(argv)

    out_root = Path(args.out_root) if args.out_root else repo_path(".")
    exp = args.experiment
    pred_path = out_root / "predictions" / "phone_test" / exp / "predictions.csv"
    if not pred_path.exists():
        ap.error(f"missing {pred_path} - run src.evaluate for {exp} first")
    summary = json.loads((out_root / "results" / exp / "summary.json").read_text(encoding="utf-8"))
    preds = load_predictions(pred_path)
    notes_csv = Path(args.notes) if args.notes else out_root / "reports" / "failure_gallery_notes.csv"
    notes = {}
    if notes_csv.exists():
        for r in read_csv_rows(notes_csv):
            notes[r["image_id"]] = {"cause": r.get("cause", "").strip(), "note": r.get("note", "").strip()}

    rows = build_rows(preds, notes)
    manifest = {r["image_id"]: r["relative_path"] for r in read_csv_rows(out_root / "data" / "test_manifest.csv")}

    out_csv = out_root / "reports" / "failure_gallery.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "true_class", "predicted_class", "confidence",
                                          "selective", "cause", "note"])
        w.writeheader()
        w.writerows(rows)

    n_acc = sum(1 for r in rows if r["selective"] == "accepted")
    n_abs = len(rows) - n_acc
    title = (f"Failure-analysis gallery - phone test, {summary['model']} seed {summary['seed']} ({exp}) - "
             f"{len(rows)} errors of 209 photos ({n_acc} accepted, {n_abs} abstained)")
    out_png = out_root / "reports" / "figures" / "failure_gallery.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    make_sheet(rows, manifest, out_root, out_png, title, per_group=args.per_group)

    counts = defaultdict(int)
    for r in rows:
        counts[r["cause"]] += 1
    print(f"[failure_gallery] {exp}: {len(rows)} phone-test errors -> {out_csv.name} / {out_png.name}")
    for g in CAUSE_ORDER:
        if counts.get(g):
            print(f"  {g:22s} {counts[g]}")
    print("  accepted among errors:", n_acc, "| abstained:", n_abs)


if __name__ == "__main__":
    main()
