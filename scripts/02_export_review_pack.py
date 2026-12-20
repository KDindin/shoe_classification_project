"""
Build a local-review pack for fixing mislabelled training images — DSSC5113 (Phase 2)

Why: reviewing 87+ contact sheets in Kaggle is unusable. This writes ONE zip that
contains the images of the project classes (after dropping src2 "Shoe"), mirroring
the source folder layout, plus a manifest.csv. You download it once, delete the
mislabelled pictures locally, and a local script turns the deleted files into
exclude rows for data/label_overrides.csv. Kaggle never needs the images back.

Run in the Kaggle notebook (both datasets added via + Add Input). It uses
/kaggle/working/split/train.csv + val.csv if present (from
04_build_trainval_split.py); if they are missing it discovers the images
from /kaggle/input directly, so you can run it BEFORE the split script.

Output:
  /kaggle/working/review_pack/review_pack.zip
      images/<rel under /kaggle/input>     the class images (same folder names,
                                             so a picture's folder = its label)
      manifest.csv                          rel,class_name,source  (one row per image)
  /kaggle/working/review_pack/README.txt

The zip is ~300 MB. If the notebook output size is a problem, set
ZIP_PER_CLASS = True to get one zip per class instead.
"""

import csv
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/kaggle/input")
SPLIT_DIR = Path("/kaggle/working/split")      # from 04_build_trainval_split.py
OUT = Path("/kaggle/working/review_pack")
OUT.mkdir(parents=True, exist_ok=True)

ZIP_PER_CLASS = False            # True -> review_pack_<class>.zip per class
MAX_PER_CLASS = None             # e.g. 1500 to zip a downside sample per class

CLASSES = ["ballet_flat", "boat_shoe", "boot", "brogue", "clog", "sandal", "sneaker"]

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAP = {
    ("src1_shoes13k", "Ballet Flat"): "ballet_flat",
    ("src1_shoes13k", "Boat"): "boat_shoe",
    ("src1_shoes13k", "Brogue"): "brogue",
    ("src1_shoes13k", "Clog"): "clog",
    ("src1_shoes13k", "Sneaker"): "sneaker",
    ("src2_shoe_sandal_boot", "Sandal"): "sandal",
    ("src2_shoe_sandal_boot", "Boot"): "boot",
    ("src2_shoe_sandal_boot", "Shoe"): None,          # excluded by design
}
MAP_NORM = {(s, c.strip().lower()): v for (s, c), v in MAP.items()}


def source_of(rel_parts):
    s = "/".join(p.lower() for p in rel_parts[:4])
    if "shoe-vs-sandal-vs-boot" in s or "hasib" in s:
        return "src2_shoe_sandal_boot"
    return "src1_shoes13k"


def discover_from_input():
    """Fallback: walk /kaggle/input and map folder -> class directly."""
    rows = []
    for owner in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for f in owner.rglob("*"):
            if f.suffix.lower() not in IMG_EXT or not f.is_file():
                continue
            rel = f.relative_to(ROOT).parts
            src = source_of(rel)
            cls = MAP_NORM.get((src, f.parent.name.strip().lower()), "UNMAPPED")
            if cls in CLASSES:
                rows.append({"rel": "/".join(rel), "class_name": cls,
                             "split": "review", "source": src})
    rows.sort(key=lambda r: r["rel"])
    return rows


# The class of each image comes from the split files (they already contain the
# exact set of images the model would train/validate on, after dedup and
# overrides). If the split files are missing, discover from /kaggle/input.
def load_manifest():
    rows = []
    missing = [SPLIT_DIR / n for n in ("train.csv", "val.csv")
               if not (SPLIT_DIR / n).exists()]
    if missing:
        print(f"NOTE: {missing[0]} not found -> discovering images from /kaggle/input "
              "(no dedup applied; the split script still dedups later)")
        return discover_from_input()
    for name in ("train.csv", "val.csv"):
        p = SPLIT_DIR / name
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append({"rel": r["rel"], "class_name": r["project_class"],
                             "split": name[:-4], "source": r["source"]})
    return rows


def main():
    rows = load_manifest()
    print(f"images in the pack: {len(rows)}")
    if rows and rows[0].get("split") == "review":
        print("  (fallback mode: pack = all mapped class images; exact duplicates are "
              "still collapsed later by 04_build_trainval_split.py — deleting one "
              "copy of an identical pair is harmless)")

    # optional per-class cap (deterministic sample)
    if MAX_PER_CLASS:
        import random
        rng = random.Random(5113)
        by_c = defaultdict(list)
        for r in rows:
            by_c[r["class_name"]].append(r)
        picked = []
        for c in CLASSES:
            items = sorted(by_c[c], key=lambda r: r["rel"])
            rng.shuffle(items)
            picked.extend(items[:MAX_PER_CLASS])
        rows = sorted(picked, key=lambda r: r["rel"])
        print(f"capped to {len(rows)} images for the pack")

    for r in rows:
        r["path"] = str(ROOT / r["rel"])

    # write manifest (only the public columns; 'path' is internal)
    MAN_FIELDS = ["rel", "class_name", "split", "source"]
    man = OUT / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MAN_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    missing = [r for r in rows if not Path(r["path"]).is_file()]
    if missing:
        print(f"WARNING: {len(missing)} files not found on disk (first: {missing[0]['rel']})")

    def zip_name(r, seen):
        """Short, unique zip path: images/<class>/<filename>; if the name
        repeats within a class (it does: 'boot (1).jpg' can exist in several
        source splits), append a counter."""
        base = f"images/{r['class_name']}/{Path(r['path']).name}"
        k = seen[base]
        seen[base] = k + 1
        if k == 0:
            return base
        p = Path(base)
        return f"images/{r['class_name']}/{p.stem}__{k}{p.suffix}"

    def add_to_zip(zf, items):
        seen = Counter()
        files_rows = []
        for r in items:
            if Path(r["path"]).is_file():
                zname = zip_name(r, seen)
                zf.write(r["path"], zname)
                files_rows.append({"zip_path": zname, "rel": r["rel"],
                                   "class_name": r["class_name"]})
        with (OUT / "_files.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["zip_path", "rel", "class_name"])
            w.writeheader()
            w.writerows(files_rows)
        zf.writestr("files.csv", (OUT / "_files.csv").read_text(encoding="utf-8"))
        zf.writestr("manifest.csv", man.read_text(encoding="utf-8"))

    if ZIP_PER_CLASS:
        for c in CLASSES:
            items = [r for r in rows if r["class_name"] == c and Path(r["path"]).is_file()]
            zpath = OUT / f"review_pack_{c}.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
                add_to_zip(zf, items)
            print(f"{c}: {len(items)} images -> {zpath.name} ({zpath.stat().st_size/1e6:.0f} MB)")
    else:
        zpath = OUT / "review_pack.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
            add_to_zip(zf, rows)
        print(f"all: {len(rows)} images -> {zpath.name} ({zpath.stat().st_size/1e6:.0f} MB)")

    (OUT / "README.txt").write_text(
        "review_pack.zip contains:\n"
        "  images/<class>/<file>   the class images (folder name = label)\n"
        "  manifest.csv            rel,class_name,split,source\n"
        "Delete the mislabelled pictures from images/ locally, then run\n"
        "  python scripts/03_build_overrides_from_deletions.py <extracted folder>\n"
        "to create label_overrides.csv (exclude rows) and upload it to the repo\n"
        "data/ folder. 04_build_trainval_split.py applies it.\n", encoding="utf-8")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
