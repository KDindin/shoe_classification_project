"""
Experiment 2 — add a second, independent source for the two problem classes
(boot, sandal) and build the v2 train/validation split.

DSSC5113 Final Project (Phase 7, experiment 2)

Run in a Kaggle notebook with the three datasets attached via "+ Add Input":
  - utkarshsaxenadn/shoes-classification-dataset-13k-images      (src1)
  - hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images     (src2)
  - noobyogi0100/shoe-dataset                                      (src3 — new)

Only two classes of the new dataset are used:
  boots   -> boot
  sandals -> sandal
Everything else in the new dataset (flip_flops, loafers, sneakers, soccer_shoes)
is ignored by design (not one of the 7 project classes / not needed).

Why: in the first experiment boot and sandal existed only as tiny 136x102
src2 thumbnails and were never predicted on phone photos (phone F1 = 0).
The new dataset adds ~300 diverse real-world photos per class (CC0 licence).

Balanced old + new mix for boot and sandal:
  - new images: stratified 80/20 train/val (same seed 5113);
  - old src2 images of that class: the same number of train / val rows as the
    new ones (sampled deterministically, seed 5113) -> old:new = 1:1 in both
    splits;
  - the other 5 classes are unchanged from data/train.csv / data/val.csv.
  - data/train.csv, data/val.csv (v1) are NOT modified — v2 files are new.

Outputs (in OUT, default /kaggle/working/split_v2/ — copy into repo data/):
  - new_source.csv          kept new-dataset rows (rel, source, source_class,
                            project_class, sha256, width, height)
  - train_v2.csv            rel, source, source_class, project_class, sha256
  - val_v2.csv              same columns
  - split_summary_v2.json   counts / rules
  - cleaning_report_v2.csv  per class x source counts before / after / train / val

The CSVs use Kaggle-relative paths (relative to /kaggle/input), like
data/train.csv: e.g. "datasets/noobyogi0100/shoe-dataset/shoeTypeClassifierDataset/training/boots/image1.jpg".
"""
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/split_v2")
OUT.mkdir(parents=True, exist_ok=True)

# repository root on Kaggle (git clone), for the v1 CSVs + test manifest
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/kaggle/working/shoe_classification_project")
DATA = REPO / "data"

SEED = 5113
VAL_FRACTION = 0.20
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
READ_CHUNK = 4 << 20

CLASSES = ["ballet_flat", "boat_shoe", "boot", "brogue", "clog", "sandal", "sneaker"]
NEW_SOURCE = "src3_noobyogi_shoe"
# new dataset folder name (lower-case) -> project class
NEW_MAP = {
    "boots": "boot",
    "sandals": "sandal",
}
# new dataset folders that are ignored on purpose
IGNORED_NEW = ["flip_flops", "loafers", "sneakers", "soccer_shoes"]
# the two classes that get the balanced old + new mix
MIXED = {"boot", "sandal"}

T0 = time.time()


def say(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXT and p.is_file()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(READ_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["rel"]):
            w.writerow(r)


# ---------------------------------------------------------------------------
# 0. Load the v1 split (read-only) + frozen phone-test hashes
# ---------------------------------------------------------------------------
v1_train = read_csv(DATA / "train.csv")
v1_val = read_csv(DATA / "val.csv")
test_rows = read_csv(DATA / "test_manifest.csv")
phone_hashes = {r["sha256"].strip() for r in test_rows if r.get("sha256")}
old_rel = {r["rel"] for r in v1_train} | {r["rel"] for r in v1_val}
old_hash = {r["sha256"] for r in v1_train} | {r["sha256"] for r in v1_val}
say(f"v1 split: train {len(v1_train)} | val {len(v1_val)} | phone-test hashes {len(phone_hashes)}")

# ---------------------------------------------------------------------------
# 1. Find the new dataset under /kaggle/input
# ---------------------------------------------------------------------------
NEW_SLUG = "shoeTypeClassifierDataset"


def _looks_like_new_dataset(p: Path) -> bool:
    """Directory that holds the new dataset's class folders (boots, sandals, ...)."""
    return any((p / c).is_dir() for c in list(NEW_MAP) + IGNORED_NEW)


cands = sorted(p for p in ROOT.glob("datasets/noobyogi0100/*") if p.is_dir())
if not cands:
    # any mount location Kaggle uses: the dataset folder, its shoeTypeClassifierDataset
    # subfolder, or a class folder directly under a 'shoe' folder
    cands = sorted({p for p in ROOT.rglob(NEW_SLUG) if p.is_dir()}
                   | {p.parent for p in ROOT.rglob("boots") if p.is_dir() and "shoe" in str(p).lower()})
if not cands:
    print("ERROR: new dataset not found under /kaggle/input (add noobyogi0100/shoe-dataset via + Add Input)")
    print("dirs under /kaggle/input/datasets:", [p.name for p in (ROOT / "datasets").glob("*/*")][:20])
    sys.exit(1)
new_root = cands[0]
# descend into shoeTypeClassifierDataset / training when that is where the class folders are
sub = next((p for p in sorted(new_root.rglob(NEW_SLUG)) if p.is_dir() and _looks_like_new_dataset(p)), None)
if sub is not None:
    new_root = sub
say(f"new dataset root: {new_root}")

# class folders anywhere under the dataset root (case-insensitive)
cls_dirs = defaultdict(list)
for d in new_root.rglob("*"):
    if d.is_dir() and d.name.strip().lower() in list(NEW_MAP) + IGNORED_NEW:
        cls_dirs[d.name.strip().lower()].append(d)
say("new dataset class dirs: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(cls_dirs.items())))

# ---------------------------------------------------------------------------
# 2. Collect the two useful classes (boots -> boot, sandals -> sandal)
# ---------------------------------------------------------------------------
new_rows = []
skipped_bad = 0
for folder_lc, project_class in NEW_MAP.items():
    for d in cls_dirs.get(folder_lc, []):
        for f in sorted(d.rglob("*")):
            if not is_image(f):
                continue
            rel = "/".join(f.relative_to(ROOT).parts)
            try:
                with Image.open(f) as im:
                    im.verify()
                with Image.open(f) as im:
                    w, h = im.size
            except Exception:
                skipped_bad += 1
                continue
            new_rows.append({
                "rel": rel,
                "path": str(f),
                "source": NEW_SOURCE,
                "source_class": f.parent.name,
                "project_class": project_class,
                "sha256": sha256(f),
                "width": w,
                "height": h,
            })
say(f"new images (boots+sandals): {len(new_rows)} (broken skipped: {skipped_bad})")
if not new_rows:
    print("ERROR: no boots/sandals images found in the new dataset")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 3. Cleaning: exact dups, phone overlap, old-data overlap, cross-class conflicts
# ---------------------------------------------------------------------------
# dedup inside the new source (keep lowest rel)
by_hash = defaultdict(list)
for r in new_rows:
    by_hash[r["sha256"]].append(r)
new_kept, new_dup = [], []
new_conflict = []
for h, g in sorted(by_hash.items()):
    g.sort(key=lambda r: r["rel"])
    if len({x["project_class"] for x in g}) > 1:
        new_conflict.extend(g)
    else:
        new_kept.append(g[0])
        new_dup.extend(g[1:])
drop_phone = [r for r in new_kept if r["sha256"] in phone_hashes]
drop_old_hash = [r for r in new_kept if r["sha256"] in old_hash]
drop_old_rel = [r for r in new_kept if r["rel"] in old_rel]
drop = {r["rel"] for r in drop_phone + drop_old_hash + drop_old_rel}
new_kept = [r for r in new_kept if r["rel"] not in drop]
say(f"cleaning: new kept {len(new_kept)} | dup-in-new {len(new_dup)} | cross-class conflict {len(new_conflict)} "
    f"| dup-of-old-hash {len(drop_old_hash)} | dup-of-old-rel {len(drop_old_rel)} | phone-test overlap {len(drop_phone)}")
if drop_phone:
    print("  WARNING: phone-test overlap found and dropped:", [r["rel"] for r in drop_phone][:10])

new_counts = Counter(r["project_class"] for r in new_kept)
say(f"cleaned new images per class: {dict(new_counts)}")

# ---------------------------------------------------------------------------
# 4. Split the new images 80/20 per class (seed 5113) and build the balanced mix
# ---------------------------------------------------------------------------
rng = random.Random(SEED)
new_train, new_val = [], []
for cls in CLASSES:
    items = sorted((r for r in new_kept if r["project_class"] == cls), key=lambda r: r["rel"])
    rng.shuffle(items)
    n_val = round(len(items) * VAL_FRACTION)
    new_val.extend(items[:n_val])
    new_train.extend(items[n_val:])

nt = Counter(r["project_class"] for r in new_train)
nv = Counter(r["project_class"] for r in new_val)
say(f"new split: train {dict(nt)} | val {dict(nv)}")

# old src2 rows per class (from v1) -> deterministic sample of the same size as the new ones
old_by_cls_split = defaultdict(lambda: {"train": [], "val": []})
for split, rows in (("train", v1_train), ("val", v1_val)):
    for r in rows:
        old_by_cls_split[r["project_class"]][split].append(r)

train_v2, val_v2 = [], []
report = []
for cls in CLASSES:
    rng_cls = random.Random(SEED + CLASSES.index(cls))
    if cls in MIXED:
        tr_new = [r for r in new_train if r["project_class"] == cls]
        va_new = [r for r in new_val if r["project_class"] == cls]
        # balanced 1:1 old:new in train and in val (old src2 rows sampled to the new count)
        want_tr = min(len(tr_new), len(old_by_cls_split[cls]["train"]))
        want_va = min(len(va_new), len(old_by_cls_split[cls]["val"]))
        old_tr = list(old_by_cls_split[cls]["train"]); rng_cls.shuffle(old_tr); old_tr = old_tr[:want_tr]
        old_va = list(old_by_cls_split[cls]["val"]); rng_cls.shuffle(old_va); old_va = old_va[:want_va]
        train_v2.extend(old_tr + tr_new)
        val_v2.extend(old_va + va_new)
        report.append({"class_name": cls, "source": "src2_shoe_sandal_boot",
                       "v1_train": len(old_by_cls_split[cls]["train"]),
                       "v1_val": len(old_by_cls_split[cls]["val"]),
                       "new_avail": new_counts.get(cls, 0),
                       "new_train": len(tr_new), "new_val": len(va_new),
                       "v2_train": len(old_tr) + len(tr_new), "v2_val": len(old_va) + len(va_new)})
        report.append({"class_name": cls, "source": NEW_SOURCE,
                       "v1_train": 0, "v1_val": 0, "new_avail": new_counts.get(cls, 0),
                       "new_train": len(tr_new), "new_val": len(va_new),
                       "v2_train": len(tr_new), "v2_val": len(va_new)})
    else:
        tr = list(old_by_cls_split[cls]["train"])
        va = list(old_by_cls_split[cls]["val"])
        # no new / old change for the other 5 classes: identical to v1
        train_v2.extend(tr)
        val_v2.extend(va)
        report.append({"class_name": cls, "source": "src1_shoes13k",
                       "v1_train": len(tr), "v1_val": len(va), "new_avail": 0,
                       "new_train": 0, "new_val": 0, "v2_train": len(tr), "v2_val": len(va)})

# sanity checks
tr_hashes = {r["sha256"] for r in train_v2}
va_hashes = {r["sha256"] for r in val_v2}
assert not (tr_hashes & va_hashes), "duplicate hash across v2 train/val!"
for cls in CLASSES:
    assert any(r["project_class"] == cls for r in train_v2), f"{cls} missing from v2 train"
    assert any(r["project_class"] == cls for r in val_v2), f"{cls} missing from v2 val"
assert not (tr_hashes & phone_hashes) and not (va_hashes & phone_hashes), "phone photo in v2 split!"
say(f"v2 split (seed {SEED}): train {len(train_v2)} | val {len(val_v2)}")

# ---------------------------------------------------------------------------
# 5. Write outputs
# ---------------------------------------------------------------------------
COLS = ["rel", "source", "source_class", "project_class", "sha256"]
NEW_COLS = ["rel", "source", "source_class", "project_class", "sha256", "width", "height"]

write_csv(OUT / "new_source.csv", new_kept, NEW_COLS)
write_csv(OUT / "train_v2.csv", train_v2, COLS)
write_csv(OUT / "val_v2.csv", val_v2, COLS)

with open(OUT / "cleaning_report_v2.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["class_name", "source", "v1_train", "v1_val", "new_avail",
                                       "new_train", "new_val", "v2_train", "v2_val"])
    w.writeheader()
    w.writerows(report)

per_class = {}
for cls in CLASSES:
    per_class[cls] = {
        "train": sum(1 for r in train_v2 if r["project_class"] == cls),
        "val": sum(1 for r in val_v2 if r["project_class"] == cls),
        "train_new_source": sum(1 for r in train_v2 if r["project_class"] == cls and r["source"] == NEW_SOURCE),
        "val_new_source": sum(1 for r in val_v2 if r["project_class"] == cls and r["source"] == NEW_SOURCE),
        "train_src2": sum(1 for r in train_v2 if r["project_class"] == cls and r["source"] == "src2_shoe_sandal_boot"),
        "val_src2": sum(1 for r in val_v2 if r["project_class"] == cls and r["source"] == "src2_shoe_sandal_boot"),
    }

summary = {
    "experiment": "exp2_new_boot_sandal_source",
    "seed": SEED,
    "val_fraction": VAL_FRACTION,
    "new_source": NEW_SOURCE,
    "new_dataset": "noobyogi0100/shoe-dataset (CC0)",
    "new_class_map": NEW_MAP,
    "new_ignored_classes": IGNORED_NEW,
    "new_images_found": len(new_rows),
    "new_images_kept": len(new_kept),
    "new_images_train": len(new_train),
    "new_images_val": len(new_val),
    "new_dropped_dup_in_new": len(new_dup),
    "new_dropped_cross_class_conflict": len(new_conflict),
    "new_dropped_dup_of_old_hash": len(drop_old_hash),
    "new_dropped_dup_of_old_rel": len(drop_old_rel),
    "new_dropped_phone_overlap": len(drop_phone),
    "new_broken_images": skipped_bad,
    "v1_total": len(v1_train) + len(v1_val),
    "v2_total": len(train_v2) + len(val_v2),
    "v2_train_total": len(train_v2),
    "v2_val_total": len(val_v2),
    "per_class": per_class,
    "rules": [
        "new dataset only used for boots->boot and sandals->sandal (other 4 classes ignored)",
        "exact duplicates by SHA-256 dropped (inside new source and against v1 hashes)",
        "same-bytes-different-label groups dropped",
        "phone-test hashes excluded from the new rows",
        "new images split 80/20 train/val per class, seed 5113",
        "boot and sandal: old src2 images sampled to the same count as the new images (old:new = 1:1) in train and val; seed 5113",
        "other 5 classes: identical to v1",
        "v1 files data/train.csv, data/val.csv unchanged",
    ],
}
(OUT / "split_summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\nPER-CLASS v2 COUNTS:")
print(f"  {'class':12s} {'train':>6s} {'val':>5s}  {'tr_new':>6s} {'tr_src2':>7s}")
for cls in CLASSES:
    pc = per_class[cls]
    print(f"  {cls:12s} {pc['train']:6d} {pc['val']:5d}  {pc['train_new_source']:6d} {pc['train_src2']:7d}")
print(f"  {'TOTAL':12s} {len(train_v2):6d} {len(val_v2):5d}")
say(f"DONE -> {OUT}")
print("Files:", sorted(p.name for p in OUT.iterdir()))
