"""
DEPRECATED — sheet-based label-noise review (creates 87+ sheets per class, too many
to review). Use the review-pack workflow instead:
    02_export_review_pack.py  ->  scripts/03_build_overrides_from_deletions.ps1
Kept only for reference; do not run it for the main review.

Label-noise review for the public training data — DSSC5113 (Phase 2)

/kaggle/input is READ-ONLY: public images cannot be edited on Kaggle.
Instead you record decisions in a small CSV and the split script applies them:

    data/label_overrides.csv
    rel,action,new_class,note,origin_class
    datasets/.../Ballet Flat/xxx.jpeg,exclude,,strappy sandal,ballet_flat
    datasets/.../Clog/yyy.jpeg,relabel,sandal,open-toe sandal,clog

This tool (run in a Kaggle notebook with both datasets added):
  1. For every class, builds contact sheets (30 images, 6x5, 220 px thumbs,
     index number printed on each image) under /kaggle/working/review/.
  2. Writes index_<class>.txt:  <index>  <rel path>  (so an index maps to a rel).
  3. You look at the sheets, write decisions into DECISIONS below as
        index,action,new_class,note
     and re-run the cell: decisions are merged into label_overrides.csv
     (same rel is replaced, never duplicated).
  4. Download label_overrides.csv and put it in the repo's data/ folder;
     04_build_trainval_split.py applies it (LABEL_OVERRIDES path).

Tips
  - Review only classes where you actually see problems (start with
    CLASSES_TO_REVIEW). Reviewing ALL 22k images by hand is not the goal —
    sample sheets show the typical noise level; removing the obvious errors
    you see is enough and documented.
  - You can stop after any sheet; the override file keeps what you entered.
"""

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/review")
OUT.mkdir(parents=True, exist_ok=True)
OVERRIDES = OUT / "label_overrides.csv"

CLASSES = ["ballet_flat", "boat_shoe", "boot", "brogue", "clog", "sandal", "sneaker"]
# Which classes to make sheets for. Use ALL classes or just the noisy ones.
CLASSES_TO_REVIEW = CLASSES
PER_SHEET = 30          # 6 cols x 5 rows
COLS = 6
THUMB = (220, 220)
SEED = 5113
# Cap the number of images per class in this review pass (None = all).
# e.g. 600 -> about 20 sheets per class. None -> every image.
MAX_PER_CLASS = None

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

MAP = {
    ("src1_shoes13k", "Ballet Flat"): "ballet_flat",
    ("src1_shoes13k", "Boat"): "boat_shoe",
    ("src1_shoes13k", "Brogue"): "brogue",
    ("src1_shoes13k", "Clog"): "clog",
    ("src1_shoes13k", "Sneaker"): "sneaker",
    ("src2_shoe_sandal_boot", "Sandal"): "sandal",
    ("src2_shoe_sandal_boot", "Boot"): "boot",
    ("src2_shoe_sandal_boot", "Shoe"): None,
}
MAP_NORM = {(s, c.strip().lower()): v for (s, c), v in MAP.items()}


def source_of(rel_parts):
    s = "/".join(p.lower() for p in rel_parts[:4])
    if "shoe-vs-sandal-vs-boot" in s or "hasib" in s:
        return "src2_shoe_sandal_boot"
    return "src1_shoes13k"


def list_class(cls):
    rows = []
    for owner in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for f in owner.rglob("*"):
            if f.suffix.lower() in IMG_EXT and f.is_file():
                rel = f.relative_to(ROOT).parts
                src = source_of(rel)
                pc = MAP_NORM.get((src, f.parent.name.strip().lower()), "UNMAPPED")
                if pc == cls:
                    rows.append({"rel": "/".join(rel), "path": str(f), "source": src})
    rows.sort(key=lambda r: r["rel"])
    return rows


def make_sheets(cls, per_sheet=PER_SHEET, seed=SEED, max_n=MAX_PER_CLASS):
    rows = list_class(cls)
    if max_n and len(rows) > max_n:
        rows = random.Random(seed).sample(rows, max_n)
        rows.sort(key=lambda r: r["rel"])
    rng = random.Random(seed)
    rng.shuffle(rows)
    sheets = []
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start:start + per_sheet]
        n = len(chunk)
        r = (n + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * THUMB[0], r * (THUMB[1] + 26)), "white")
        dr = ImageDraw.Draw(sheet)
        for j, rec in enumerate(chunk):
            x = (j % COLS) * THUMB[0]
            y = (j // COLS) * (THUMB[1] + 26)
            try:
                im = Image.open(rec["path"]).convert("RGB")
                im.thumbnail(THUMB)
                sheet.paste(im, (x, y))
            except Exception:
                pass
            dr.rectangle([x + 2, y + 2, x + 78, y + 26], fill="yellow")
            dr.text((x + 6, y + 8), f"#{start + j}", fill="black")
            dr.text((x + 2, y + THUMB[1] + 4), Path(rec["path"]).name[:34], fill="black")
        out = OUT / f"sheet_{cls}_{start // per_sheet:02d}.png"
        sheet.save(out)
        sheets.append(out)
    (OUT / f"index_{cls}.txt").write_text(
        "\n".join(f"{k}\t{r['rel']}" for k, r in enumerate(rows)), encoding="utf-8")
    print(f"{cls}: {len(rows)} images -> {len(sheets)} sheets")
    return rows


# ---------------------------------------------------------------------------
# Decisions: index,action,new_class,note   (index = #number on the sheet)
# actions: exclude  |  relabel
# ---------------------------------------------------------------------------
DECISIONS = """
# 0,exclude,,strappy sandal not a ballet flat
# 17,relabel,sandal,open-toe sandal
"""

VALID_ACTIONS = {"exclude", "relabel"}


def parse_decisions(block):
    """Resolve index numbers against ALL index_<class>.txt files."""
    index = {}
    for f in sorted(OUT.glob("index_*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                k, rel = line.split("\t", 1)
                index[k.strip()] = rel.strip()
    out = []
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",", 3)]
        if len(parts) < 2:
            continue
        key, action = parts[0], parts[1].lower()
        new_class = parts[2] if len(parts) > 2 else ""
        note = parts[3] if len(parts) > 3 else ""
        if action not in VALID_ACTIONS:
            print(f"  skip bad action: {line}")
            continue
        if key in index:
            rel = index[key]
        elif key.startswith("datasets/"):
            rel = key
        else:
            print(f"  skip unknown index: {line}")
            continue
        origin = ""
        parts_rel = rel.split("/")
        if len(parts_rel) >= 2:
            folder = parts_rel[-2].strip()
            origin = MAP_NORM.get((source_of(rel.split("/")[:4]), folder.lower()), "") or ""
        out.append({"rel": rel, "action": action,
                    "new_class": new_class if action == "relabel" else "",
                    "note": note, "origin_class": origin})
    return out


def merge_overrides(new_rows, path=OVERRIDES):
    old = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("rel"):
                    old[r["rel"]] = r
    for r in new_rows:
        old[r["rel"]] = r
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rel", "action", "new_class", "note", "origin_class"])
        w.writeheader()
        for rel in sorted(old):
            w.writerow(old[rel])
    print(f"overrides now: {len(old)} rows -> {path}")
    return old


# ---------------------------------------------------------------------------
def show_sheet(name):
    """Display one sheet inline in the notebook output (IPython)."""
    try:
        from IPython.display import Image, display
        p = OUT / name if not str(name).startswith("/") else Path(name)
        display(Image(filename=str(p)))
    except Exception as e:
        print("cannot display:", e)


if __name__ == "__main__":
    for cls in CLASSES_TO_REVIEW:
        make_sheets(cls)
    print(f"\nsheets in {OUT}")
    print("find your sheet files with:  sorted(p.name for p in OUT.glob('sheet_*.png'))")
    new = parse_decisions(DECISIONS)
    print(f"parsed {len(new)} decisions from DECISIONS")
    if new:
        merge_overrides(new)
    print("\nNext: put decisions in DECISIONS (index,action,new_class,note), re-run this cell,")
    print("then download", OVERRIDES)
    print("\nTo look at a sheet inside the notebook:  show_sheet('sheet_ballet_flat_00.png')")
