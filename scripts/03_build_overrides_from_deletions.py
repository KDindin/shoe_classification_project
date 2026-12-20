"""
Local: turn deleted review-pack images into label_overrides.csv (exclude rows).

Usage (on your PC, with Python):
    python 03_build_overrides_from_deletions.py <extracted review_pack folder> [--out label_overrides.csv]

Expects the folder you extracted review_pack.zip into. It contains:
    files.csv      zip_path,rel,class_name     (written by the Kaggle export)
    images/<class>/<file>                      the pictures

You delete the mislabelled pictures from images/. This script compares files.csv
with what is still on disk:
    - every image that is GONE  -> exclude row (the fix you made)
    - every image that is there -> nothing
It writes label_overrides.csv (same format 04_build_trainval_split.py reads):
    rel,action,new_class,note,origin_class

Behaviour with an existing overrides file: rows for files that are still present
are kept (e.g. earlier relabel rows); rows for deleted files become exclude.
"""

import argparse
import csv
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="extracted review_pack folder (contains files.csv and images/)")
    ap.add_argument("--out", default="label_overrides.csv")
    ap.add_argument("--existing", default=None,
                    help="existing label_overrides.csv to merge into (optional)")
    args = ap.parse_args()

    folder = Path(args.folder)
    files_csv = folder / "files.csv"
    if not files_csv.exists():
        sys.exit(f"files.csv not found in {folder}")

    with open(files_csv, newline="", encoding="utf-8") as fh:
        files = [r for r in csv.DictReader(fh) if r.get("zip_path") and r.get("rel")]

    present, deleted = [], []
    for r in files:
        p = folder / r["zip_path"]
        (present if p.is_file() else deleted).append(r)

    print(f"pack images: {len(files)} | still present: {len(present)} | deleted: {len(deleted)}")

    # Guard: if almost everything is missing, the pack was probably not extracted
    # fully (or the wrong folder was given) — refuse to exclude ~all the data.
    if len(files) and len(deleted) > 0.5 * len(files):
        sys.exit(
            f"REFUSING: {len(deleted)} of {len(files)} images are missing — that looks like "
            "an incomplete extraction, not a review. Extract review_pack.zip fully, "
            "then run again.")
    if len(deleted) > 0.10 * len(files) and len(deleted) > 200:
        print(f"WARNING: {len(deleted)} images missing ({len(deleted)/len(files):.1%}). "
              "If that is not intentional, press Ctrl+C and check the folder.")

    # carry over existing overrides (e.g. relabel rows from an earlier review pass)
    existing = {}
    if args.existing and Path(args.existing).exists():
        with open(args.existing, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("rel"):
                    existing[r["rel"]] = r
    deleted_rels = {r["rel"] for r in deleted}

    out = {}
    for rel, r in existing.items():
        if rel in deleted_rels:
            continue                       # becomes exclude below
        out[rel] = r                       # still present -> keep (relabel/exclude stays)
    for r in deleted:
        out[r["rel"]] = {"rel": r["rel"], "action": "exclude", "new_class": "",
                         "note": "deleted locally during label review",
                         "origin_class": r.get("class_name", "")}

    # report counts per class
    from collections import Counter
    by_cls = Counter(r.get("class_name", "") for r in deleted)
    print("deleted by class:", dict(by_cls))

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rel", "action", "new_class", "note", "origin_class"])
        w.writeheader()
        for rel in sorted(out):
            w.writerow(out[rel])
    print(f"wrote {len(out)} override rows -> {args.out}")
    if not deleted:
        print("NOTE: nothing was deleted (or you pointed at the wrong folder) -> "
              "the override file will only contain earlier rows.")


if __name__ == "__main__":
    main()
