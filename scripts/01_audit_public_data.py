"""
Public training data audit - DSSC5113 Final Project (Phase 2)

Run this in a Kaggle notebook (GPU on, Internet off is fine) AFTER you add
both datasets to the notebook via "+ Add Input" (Datasets tab):
  - utkarshsaxenadn/shoes-classification-dataset-13k-images
  - hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images

Read-only on /kaggle/input (never modifies source data).

Resumable: progress is checkpointed to /kaggle/working/audit/checkpoint.json.
If the run is interrupted (or a cell is re-run), finished images are skipped.
Delete that file to start over.

Outputs (saved in /kaggle/working/audit/):
  - structure.txt            what folders/files were found
  - all_images.csv           one row per image: source, class, sha256, dims, size, status
  - dedup_report.csv         exact duplicates (same sha256) within and across sources
  - match_report.csv         per-source per-class counts + mapping to project classes
  - class_counts.csv         final counts after mapping + exact dedup
  - sample_sheet_*.png       contact sheets for visual inspection
  - mapping_proposal.json    source class -> project class mapping used
  - checkpoint.json          resumable progress state
"""

import json
import random
import time
import traceback
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/audit")
OUT.mkdir(parents=True, exist_ok=True)
CKPT = OUT / "checkpoint.json"

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CHECK_EVERY = 250          # images per progress line
SAVE_EVERY_S = 5.0         # checkpoint at least this often
VERIFY_MAX_PIXELS = 40_000_000   # decompress-check only images up to this size
READ_CHUNK = 4 << 20       # 4 MB buffer for hashing
MAX_HASH_WORKERS = 8       # threads for hashing (Kaggle CPU notebook has 4 vCPUs)


# ---------------------------------------------------------------------------
# 0. Checkpoint helpers (atomic write, so a killed kernel cannot corrupt it)
# ---------------------------------------------------------------------------
def load_ckpt():
    if CKPT.exists():
        try:
            return json.loads(CKPT.read_text(encoding="utf-8"))
        except Exception as e:  # corrupted checkpoint -> start fresh
            print(f"[warn] could not read checkpoint ({e!r}); starting fresh")
    return {}


def save_ckpt(state):
    tmp = CKPT.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(CKPT)


state = load_ckpt()

T0 = time.time()


def stamp():
    return f"[{time.time() - T0:6.1f}s]"


def say(msg):
    print(f"{stamp()} {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Discover what the two datasets actually look like on disk
# ---------------------------------------------------------------------------
def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXT and p.is_file()


def source_of(rel_parts):
    s = "/".join(p.lower() for p in rel_parts[:4])
    if "shoe-vs-sandal-vs-boot" in s or "hasib" in s:
        return "src2_shoe_sandal_boot"
    return "src1_shoes13k"


MAP = {
    ("src1_shoes13k", "Ballet Flat"): "ballet_flat",
    ("src1_shoes13k", "Boat"): "boat_shoe",
    ("src1_shoes13k", "Brogue"): "brogue",
    ("src1_shoes13k", "Clog"): "clog",
    ("src1_shoes13k", "Sneaker"): "sneaker",
    ("src2_shoe_sandal_boot", "Sandal"): "sandal",
    ("src2_shoe_sandal_boot", "Boot"): "boot",
    ("src2_shoe_sandal_boot", "Shoe"): None,   # excluded by design
}
MAP_NORM = {(s, c.strip().lower()): v for (s, c), v in MAP.items()}


def map_class(src, cls):
    return MAP_NORM.get((src, cls.strip().lower()), "UNMAPPED")


def discover():
    """Walk /kaggle/input once; cache the found image list in the checkpoint."""
    if state.get("images"):
        say(f"checkpoint: reusing discovered image list ({len(state['images'])} images)")
        return state["images"]

    say("scanning /kaggle/input ...")
    lines = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir():
            continue
        lines.append(f"TOP: {d}")
        for sub in sorted(d.rglob("*")):
            rel = sub.relative_to(ROOT)
            if sub.is_dir() and len(rel.parts) <= 4:
                n = sum(1 for x in sub.iterdir() if is_image(x))
                lines.append(f"  dir  {rel}  (files directly inside: {n})")
            elif sub.is_file() and len(rel.parts) <= 3 and sub.suffix.lower() not in IMG_EXT:
                lines.append(f"  file {rel}  ({sub.stat().st_size} bytes)")
    (OUT / "structure.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:80]))
    say(f"full structure in {OUT / 'structure.txt'}")

    images = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for f in d.rglob("*"):
            if not is_image(f):
                continue
            rel = f.relative_to(ROOT).parts
            src = source_of(rel)
            cls = f.parent.name
            images.append({
                "source": src,
                "source_class": cls,
                "path": str(f),
                "rel": "/".join(rel),
                "project_class": map_class(src, cls),
            })
    images.sort(key=lambda r: r["path"])   # deterministic order for resume

    state["images"] = images
    state.setdefault("hashes", {})         # rel -> sha256
    state.setdefault("checks", {})         # rel -> {width, height, size, ok, error}
    save_ckpt(state)
    say(f"found {len(images)} images; list saved to checkpoint")
    return images


images = discover()
by_rel = {r["rel"]: r for r in images}
n_total = len(images)

# ---------------------------------------------------------------------------
# 2. Fast pass: SHA-256 of every file (large buffered reads, thread pool)
# ---------------------------------------------------------------------------
say(f"STEP 2/5 hashing {n_total} images")
state.setdefault("hashes", {})


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(READ_CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


todo = [r for r in images if r["rel"] not in state["hashes"]]
if todo:
    say(f"  {n_total - len(todo)} already hashed, {len(todo)} to go")
    import concurrent.futures as cf

    def hash_one(rec):
        try:
            return rec["rel"], _sha256(rec["path"]), None
        except Exception as e:
            return rec["rel"], None, repr(e)

    workers = min(MAX_HASH_WORKERS, (len(todo) + 63) // 64) or 1
    # On a network mount (Kaggle mounts /kaggle/input over gcsfuse) parallel
    # reads usually do not speed up hashing; keep it single-threaded there.
    try:
        import subprocess
        fstype = subprocess.run(["stat", "-f", "-c", "%T", "/kaggle/input"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        fstype = ""
    if fstype and fstype not in ("ext2/ext3", "ext4", "xfs", "btrfs", "overlay", "tmpfs", "zfs", "f2fs"):
        workers = 1
    say(f"  hashing with {workers} worker(s), filesystem: {fstype or 'unknown'}")
    last_save = time.time()
    done = n_total - len(todo)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for rel, h, err in ex.map(hash_one, todo, chunksize=64):
            done += 1
            if err:
                state["hashes"][rel] = f"ERROR:{err}"
            else:
                state["hashes"][rel] = h
            if done % CHECK_EVERY == 0 or done == n_total:
                say(f"  hashed {done}/{n_total} ({done / n_total:5.1%})")
                if time.time() - last_save > SAVE_EVERY_S:
                    save_ckpt(state)
                    last_save = time.time()
    save_ckpt(state)
else:
    say("  all hashes already in checkpoint")

# ---------------------------------------------------------------------------
# 3. Image check: open + header read + full decode (one pass per image)
#    Records width/height and catches broken or truncated files.
# ---------------------------------------------------------------------------
say(f"STEP 3/5 checking {n_total} images (decode)")
state.setdefault("checks", {})
todo = [r for r in images if r["rel"] not in state["checks"]]
if todo:
    say(f"  {n_total - len(todo)} already checked, {len(todo)} to go")
    done = n_total - len(todo)
    last_save = time.time()
    for rec in todo:
        rel = rec["rel"]
        info = {"ok": False, "width": None, "height": None, "size": None,
                "error": None, "decode_ok": False}
        try:
            info["size"] = Path(rec["path"]).stat().st_size
            with Image.open(rec["path"]) as im:
                info["width"], info["height"] = im.size
                info["format"] = im.format
                n_px = im.size[0] * im.size[1]
                if n_px <= VERIFY_MAX_PIXELS:
                    im.load()               # full decode -> catches truncation
                    info["decode_ok"] = True
                else:
                    im.verify()             # too big to fully decode: verify only
                    info["decode_ok"] = True
            info["ok"] = True
        except Exception as e:
            info["error"] = repr(e)
        state["checks"][rel] = info
        done += 1
        if done % CHECK_EVERY == 0 or done == n_total:
            say(f"  checked {done}/{n_total} ({done / n_total:5.1%})")
            if time.time() - last_save > SAVE_EVERY_S:
                save_ckpt(state)
                last_save = time.time()
    save_ckpt(state)
else:
    say("  all image checks already in checkpoint")

# ---------------------------------------------------------------------------
# 4. Build the table & duplicate report from the checkpoint
# ---------------------------------------------------------------------------
say("STEP 4/5 building tables")
rows = []
for r in images:
    h = state["hashes"].get(r["rel"], "")
    c = state["checks"].get(r["rel"], {})
    rows.append({
        **r,
        "sha256": "" if h.startswith("ERROR:") else h,
        "hash_error": h[len("ERROR:"):] if h.startswith("ERROR:") else "",
        "size": c.get("size"),
        "width": c.get("width"),
        "height": c.get("height"),
        "format": c.get("format"),
        "ok": c.get("ok", False),
        "decode_ok": c.get("decode_ok", False),
        "error": c.get("error") or "",
    })


def to_csv(path, rows, cols=None):
    cols = cols or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


to_csv(OUT / "all_images.csv", rows)

groups = {}
for r in rows:
    if r["sha256"]:
        groups.setdefault(r["sha256"], []).append(r)
dup_groups = {h: g for h, g in groups.items() if len(g) > 1}
dup_rows = []
for h in sorted(dup_groups):
    for r in dup_groups[h]:
        dup_rows.append({**r, "dup_group_size": len(dup_groups[h])})
to_csv(OUT / "dedup_report.csv", dup_rows)
say(f"  exact duplicate groups: {len(dup_groups)} | files involved: {len(dup_rows)}")

release_ok = sum(1 for r in rows if r["ok"])
broken = [r for r in rows if not r["ok"]]
say(f"  readable images: {release_ok}/{n_total} | broken: {len(broken)}")
if broken:
    for r in broken[:20]:
        print("   broken:", r["rel"], r["error"])

# cross-source duplicate summary
cross = sum(1 for g in dup_groups.values() if len({x["source"] for x in g}) > 1)
say(f"  duplicate groups spanning both sources: {cross}")

# ---------------------------------------------------------------------------
# 5. Contact sheets (one per source-class, 30 random images)
# ---------------------------------------------------------------------------
say("STEP 5/5 writing contact sheets + reports")
random.seed(42)


def contact_sheet(paths, out_path, cols=6, thumb=(140, 140)):
    rows_n = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb[0], rows_n * (thumb[1] + 18)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, p in enumerate(paths):
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail(thumb)
            x = (i % cols) * thumb[0]
            y = (i // cols) * (thumb[1] + 18)
            sheet.paste(im, (x, y))
            dr.text((x + 2, y + thumb[1] + 2), Path(p).name[:22], fill="black")
        except Exception:
            pass
    sheet.save(out_path)


by_sc = {}
for r in rows:
    by_sc.setdefault((r["source"], r["source_class"]), []).append(r)
for (src, scls), g in sorted(by_sc.items()):
    random.Random(42).shuffle(g)
    paths = [x["path"] for x in g[:30]]
    safe = f"{src}__{scls}".replace(" ", "_")
    contact_sheet(paths, OUT / f"sample_sheet_{safe}.png")
    say(f"  sheet: {safe} ({len(paths)} images)")

# report tables
from collections import Counter
per = Counter()
broken_per = Counter()
for r in rows:
    per[(r["source"], r["source_class"], r["project_class"])] += 1
    if not r["ok"]:
        broken_per[(r["source"], r["source_class"], r["project_class"])] += 1
rep = [{"source": s, "source_class": c, "project_class": p,
        "images": n, "broken": broken_per[(s, c, p)]}
       for (s, c, p), n in sorted(per.items())]
to_csv(OUT / "match_report.csv", rep)

# final counts: mapped classes only, exact-dedup by sha256
seen = set()
counts = Counter()
skipped_unmapped = 0
for r in rows:
    p = r["project_class"]
    if p is None or p == "UNMAPPED":
        skipped_unmapped += 1
        continue
    if r["sha256"] and r["sha256"] not in seen:
        seen.add(r["sha256"])
        counts[p] += 1
count_rows = [{"project_class": k, "images": counts[k]}
              for k in ["ballet_flat", "boat_shoe", "boot", "brogue", "clog", "sandal", "sneaker"]]
to_csv(OUT / "class_counts.csv", count_rows)

print("\nMAPPING RESULT:")
for x in rep:
    print(f"  {x['source']:22s} {x['source_class']:13s} -> {str(x['project_class']):12s} {x['images']:6d} (broken {x['broken']})")
print("\nFINAL COUNTS (mapped classes, after exact dedup, before visual review):")
for x in count_rows:
    print(f"  {x['project_class']:12s} {x['images']:6d}")
print(f"  unmapped/excluded images skipped: {skipped_unmapped}")

json.dump({
    "mapping": {f"{s}::{c}": v for (s, c), v in MAP.items()},
    "note": "Shoe class from src2 is excluded by design; generic Shoe is never mapped to a specific class.",
    "final_counts": {x["project_class"]: x["images"] for x in count_rows},
    "total_images": n_total,
    "duplicate_groups": len(dup_groups),
    "broken": len(broken),
}, open(OUT / "mapping_proposal.json", "w"), indent=2)

say(f"checkpoint: {len(state['hashes'])} hashes, {len(state['checks'])} image checks saved")
say(f"AUDIT DONE -> {OUT}")
print("Files:", sorted(p.name for p in OUT.iterdir()))
