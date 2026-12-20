"""
Public training data cleaning + train/validation split — DSSC5113 Final Project (Phase 2)

Run in a Kaggle notebook (same notebook as the audit is fine, with both datasets
added via "+ Add Input"):
  - utkarshsaxenadn/shoes-classification-dataset-13k-images
  - hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images

What it does (all deterministic, seed = 5113):
  1. Discovers both datasets, maps source classes -> 7 project classes
     (drops src2 "Shoe" by design; leaves src1's own Train/Valid/Test split
      aside because its splits overlap with each other).
  2. Exact-dedup by SHA-256 (keeps one copy per hash).
  3. Drops the handful of files that appear under DIFFERENT labels
     (cross-class label conflicts).
  4. Stratified 80/20 train/val split per class (fixed seed).
  5. Writes the split manifest to /kaggle/working/split/

Outputs (download these into the repo's data/ folder):
  - train.csv   : rel_path, source, source_class, class_name, sha256
  - val.csv     : same columns
  - split_summary.json : seed, per-class counts train/val, rules used
  - cleaning_report.csv : per source/class counts before/after each rule

The CSVs use the Kaggle-relative path (e.g.
  "datasets/utkarshsaxenadn/.../Shoes Dataset/Train/Ballet Flat/xxx.jpeg")
so they can be resolved against /kaggle/input/<rel_path> in training.
"""

import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/split")
OUT.mkdir(parents=True, exist_ok=True)

# Optional manual label fixes (data/label_overrides.csv in the repo, or produced
# by the review tool / local deletion script). Columns:
#   rel, action (exclude|relabel), new_class, note
# The script looks for label_overrides.csv in these places (first hit wins):
#   /kaggle/working/label_overrides.csv
#   /kaggle/working/input/label_overrides.csv
#   any /kaggle/input/**/label_overrides.csv   (uploaded as a Kaggle dataset, e.g.
#       /kaggle/input/datasets/<owner>/<slug>/label_overrides.csv)
# or set LABEL_OVERRIDES to an explicit path. Set to None to skip overrides.
def _find_overrides():
    cands = [Path("/kaggle/working/label_overrides.csv"),
             Path("/kaggle/working/input/label_overrides.csv")]
    cands += sorted(Path("/kaggle/input").glob("**/label_overrides.csv"))
    for p in cands:
        if p.exists():
            return p
    return None


LABEL_OVERRIDES = _find_overrides()

SEED = 5113
VAL_FRACTION = 0.20
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
READ_CHUNK = 4 << 20

CLASSES = ["ballet_flat", "boat_shoe", "boot", "brogue", "clog", "sandal", "sneaker"]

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

T0 = time.time()


def say(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXT and p.is_file()


def source_of(rel_parts):
    s = "/".join(p.lower() for p in rel_parts[:4])
    if "shoe-vs-sandal-vs-boot" in s or "hasib" in s:
        return "src2_shoe_sandal_boot"
    return "src1_shoes13k"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(READ_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Discover
# ---------------------------------------------------------------------------
say("discovering images ...")
recs = []
for owner in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    for f in owner.rglob("*"):
        if not is_image(f):
            continue
        rel = f.relative_to(ROOT).parts
        src = source_of(rel)
        cls = f.parent.name
        recs.append({
            "rel": "/".join(rel),
            "path": str(f),
            "source": src,
            "source_class": cls,
            "project_class": MAP_NORM.get((src, cls.strip().lower()), "UNMAPPED"),
        })
recs.sort(key=lambda r: r["rel"])
say(f"found {len(recs)} images")

used = [r for r in recs if r["project_class"] in CLASSES]
raw_counts = Counter((r["project_class"], r["source"]) for r in used)   # before overrides
excluded_unmapped = [r for r in recs if r["project_class"] == "UNMAPPED"]
excluded_shoe = [r for r in recs if r["project_class"] is None]
say(f"mapped to project classes: {len(used)} | dropped 'Shoe': {len(excluded_shoe)} | unmapped: {len(excluded_unmapped)}")
if excluded_unmapped:
    print("  UNMAPPED (check source_class spelling):", Counter(r["source_class"] for r in excluded_unmapped))

# ---------------------------------------------------------------------------
# 1b. Apply manual label overrides (optional)
# ---------------------------------------------------------------------------
n_ov_excluded = n_ov_relabelled = 0
if LABEL_OVERRIDES and Path(LABEL_OVERRIDES).exists():
    ov = {}
    # utf-8-sig strips the BOM that PowerShell's Export-Csv writes (otherwise
    # the first header would be '\ufeffrel' and every row would be skipped).
    with open(LABEL_OVERRIDES, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames:
            reader.fieldnames = [h.lstrip("\ufeff").strip().lstrip('"') for h in reader.fieldnames]
        for row in reader:
            rel = (row.get("rel") or "").strip()
            if rel:
                ov[rel] = row
    say(f"label overrides file: {LABEL_OVERRIDES} -> {len(ov)} rows")
    used_by_rel = {r["rel"]: r for r in used}
    ov_excl = set()
    for rel, row in ov.items():
        action = (row.get("action") or "").strip().lower()
        r = used_by_rel.get(rel)
        if r is None:
            print(f"  [override] rel not in mapped pool, ignored: {rel}")
            continue
        if action == "exclude":
            ov_excl.add(rel)
        elif action == "relabel":
            new = (row.get("new_class") or "").strip()
            if new in CLASSES:
                r["project_class"] = new
                n_ov_relabelled += 1
            else:
                print(f"  [override] bad new_class '{new}', ignored: {rel}")
        else:
            print(f"  [override] unknown action '{action}', ignored: {rel}")
    n_ov_excluded = len(ov_excl)
    used = [r for r in used if r["rel"] not in ov_excl]
    say(f"label overrides applied: {n_ov_excluded} excluded, {n_ov_relabelled} relabelled (from {len(ov)} rows)")
else:
    say("label overrides: none (no label_overrides.csv under /kaggle/working or /kaggle/input)")
    # where did the user actually put it? show any csv with 'override' in the name
    hits = list(Path("/kaggle/input").glob("**/*override*")) + list(Path("/kaggle/working").glob("**/*override*"))
    if hits:
        print("  FOUND but not picked up:", [str(h) for h in hits[:5]])
    print("  checked: /kaggle/working/label_overrides.csv, /kaggle/working/input/label_overrides.csv, /kaggle/input/**/label_overrides.csv")

# ---------------------------------------------------------------------------
# 2. Exact dedup by SHA-256 (deterministic: lowest rel path is kept)
# ---------------------------------------------------------------------------
say(f"hashing {len(used)} images ...")
groups = defaultdict(list)
for i, r in enumerate(used):
    r["sha256"] = sha256(r["path"])
    groups[r["sha256"]].append(r)
    if (i + 1) % 2000 == 0:
        say(f"  hashed {i + 1}/{len(used)}")

kept, dropped_dup, cross_conflict = [], [], []
conflict_hashes = set()
for h, g in sorted(groups.items()):
    g.sort(key=lambda r: r["rel"])
    classes_in_group = {x["project_class"] for x in g}
    if len(classes_in_group) > 1:
        # same bytes carry different labels -> do not guess; drop the whole group
        cross_conflict.extend(g)
        conflict_hashes.add(h)
    else:
        kept.append(g[0])
        dropped_dup.extend(g[1:])

kept = [r for r in kept if r["sha256"] not in conflict_hashes]
say(f"exact dedup: {len(used)} -> {len(kept)} kept, {len(dropped_dup)} duplicate copies dropped")
say(f"cross-class conflict groups: {len(conflict_hashes)} groups, {len(cross_conflict)} files dropped")

# ---------------------------------------------------------------------------
# 3. Stratified 80/20 train/val split (per class, fixed seed)
# ---------------------------------------------------------------------------
rng = random.Random(SEED)
by_class = defaultdict(list)
for r in kept:
    by_class[r["project_class"]].append(r)

train, val = [], []
for cls in CLASSES:
    items = sorted(by_class[cls], key=lambda r: r["rel"])
    rng.shuffle(items)
    n_val = round(len(items) * VAL_FRACTION)
    val.extend(items[:n_val])
    train.extend(items[n_val:])

# sanity: no hash in both splits, every class in both
for cls in CLASSES:
    tr = [r for r in train if r["project_class"] == cls]
    va = [r for r in val if r["project_class"] == cls]
    assert tr and va, f"class {cls} missing from a split"
assert not ({r["sha256"] for r in train} & {r["sha256"] for r in val}), "duplicate hash across train/val!"

say(f"split (seed {SEED}): train {len(train)} | val {len(val)}")

# ---------------------------------------------------------------------------
# 4. Write outputs
# ---------------------------------------------------------------------------
COLS = ["rel", "source", "source_class", "project_class", "sha256"]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["rel"]):
            w.writerow(r)


write_csv(OUT / "train.csv", train)
write_csv(OUT / "val.csv", val)

# cleaning report: per source x class, before/after each rule
keys = {(cls, src) for cls in CLASSES for src in ("src1_shoes13k", "src2_shoe_sandal_boot")
        if raw_counts.get((cls, src), 0) or any(r["project_class"] == cls and r["source"] == src for r in used)}
rep = []
for cls in CLASSES:
    for src in sorted(s for c, s in keys if c == cls):
        before = raw_counts.get((cls, src), 0)
        after_dedup = sum(1 for r in kept if r["project_class"] == cls and r["source"] == src)
        tr = sum(1 for r in train if r["project_class"] == cls and r["source"] == src)
        va = sum(1 for r in val if r["project_class"] == cls and r["source"] == src)
        rep.append({"class_name": cls, "source": src, "before": before,
                    "after_dedup": after_dedup, "train": tr, "val": va,
                    "dropped_dup": before - after_dedup})
with open(OUT / "cleaning_report.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rep[0].keys()))
    w.writeheader()
    w.writerows(rep)

summary = {
    "seed": SEED,
    "val_fraction": VAL_FRACTION,
    "total_found": len(recs),
    "used_after_mapping": len(recs) - len(excluded_shoe) - len(excluded_unmapped),
    "manual_overrides_excluded": n_ov_excluded,
    "manual_overrides_relabelled": n_ov_relabelled,
    "dropped_shoe_class": len(excluded_shoe),
    "dropped_unmapped": len(excluded_unmapped),
    "dropped_duplicate_copies": len(dropped_dup),
    "dropped_cross_class_conflict_files": len(cross_conflict),
    "final_total": len(kept),
    "train_total": len(train),
    "val_total": len(val),
    "per_class": {
        cls: {
            "total": len(by_class[cls]),
            "train": sum(1 for r in train if r["project_class"] == cls),
            "val": sum(1 for r in val if r["project_class"] == cls),
            "train_src2": sum(1 for r in train if r["project_class"] == cls and r["source"] == "src2_shoe_sandal_boot"),
        }
        for cls in CLASSES
    },
    "rules": [
        "src2 'Shoe' class excluded (generic label never mapped to a specific class)",
        "src1's own Train/Valid/Test split ignored (splits overlap: 523 duplicate groups span them)",
        "exact duplicates collapsed by SHA-256, lowest rel path kept",
        "same-bytes-different-label groups dropped entirely",
        "stratified 80/20 per class, seed 5113",
        "no labeled_test_set phone photo is included",
    ],
}
(OUT / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\nPER-CLASS COUNTS:")
print(f"  {'class':12s} {'total':>6s} {'train':>6s} {'val':>5s}  src2-in-train")
for cls in CLASSES:
    pc = summary["per_class"][cls]
    print(f"  {cls:12s} {pc['total']:6d} {pc['train']:6d} {pc['val']:5d}  {pc['train_src2']:4d}")
print(f"  {'TOTAL':12s} {summary['final_total']:6d} {summary['train_total']:6d} {summary['val_total']:5d}")

say(f"DONE -> {OUT}")
print("Files:", sorted(p.name for p in OUT.iterdir()))
