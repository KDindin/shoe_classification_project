# Data Pipeline — What Was Run, In Order, With Exact Results

This file is the **single source for the report and the presentation** on how the
data was obtained, audited, cleaned and split. Every number here was produced by
the scripts in `scripts/` (copied verbatim from the Kaggle / local runs) and is
reproducible by running them in the order below.

Status: **Phase 2 (public training data) complete** — 2026-12-20.
Phase 1 (own phone test set, frozen as `test-set-v1`) is documented in
`docs/test_set_freeze.md`, `docs/labeling_guidelines.md` and README §5.
The executed Kaggle notebook of this phase (cells + outputs) is kept in
`notebooks/01_step2_data_preparation.ipynb`.

---

## 0. Environment

| Item | Value |
|---|---|
| Compute | Kaggle notebook, CPU (no GPU needed for the data steps) |
| Inputs | both public Kaggle datasets added via **+ Add Input** |
| Input mount | `/kaggle/input/datasets/<owner>/<slug>/…` (read-only) |
| Working dir | `/kaggle/working/` |
| Raw data in repo? | **No** — datasets are downloaded to Kaggle, never committed |
| Determinism | every step uses fixed seeds; split seed **5113** |

Raw dataset locations on Kaggle:

- `/kaggle/input/datasets/utkarshsaxenadn/shoes-classification-dataset-13k-images/Shoes Dataset/…`
- `/kaggle/input/datasets/hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images/Shoe vs Sandal vs Boot Dataset/…`

---

## Step 1 — Audit the two public datasets

**Script:** `scripts/01_audit_public_data.py`
(was `kaggle_public_data_audit.py`; run in Kaggle)

What it does: walks `/kaggle/input`, records the folder structure, maps each
source class to one of the 7 project classes, hashes every file (SHA-256),
checks every image decodes, writes contact sheets for visual inspection.
Resumable via `/kaggle/working/audit/checkpoint.json`; prints progress every
250 images.

**Outputs** (in `/kaggle/working/audit/`):

| File | Content |
|---|---|
| `structure.txt` | folder tree of both datasets |
| `all_images.csv` | one row per image: source, source_class, project_class, sha256, width, height, ok, error |
| `dedup_report.csv` | duplicate groups (same sha256), 3,041 rows |
| `match_report.csv` | per source × class counts, broken counts, mapping |
| `class_counts.csv` | counts after mapping + exact dedup |
| `sample_sheet_<source>__<class>.png` | 30 random images per source-class |
| `mapping_proposal.json` | the mapping used |

**Results:**

| Source | Source class | → Project class | Images |
|---|---|---|---:|
| `src1_shoes13k` | Ballet Flat | `ballet_flat` | 2,597 |
| `src1_shoes13k` | Boat | `boat_shoe` | 2,736 |
| `src1_shoes13k` | Brogue | `brogue` | 2,692 |
| `src1_shoes13k` | Clog | `clog` | 2,924 |
| `src1_shoes13k` | Sneaker | `sneaker` | 2,766 |
| `src2_shoe_sandal_boot` | Sandal | `sandal` | 5,000 |
| `src2_shoe_sandal_boot` | Boot | `boot` | 5,000 |
| `src2_shoe_sandal_boot` | Shoe | — (excluded) | 5,000 |
| **Total found** | | | **28,715** |
| **Used after dropping `Shoe`** | | | **23,715** |

- Broken/unreadable images: **0** (all 28,715 `ok = True`).
- Exact duplicate groups (SHA-256): **1,354**, files involved **3,041**, excess
  copies if one per hash is kept **1,687**.
- Duplicate groups **across** the two sources: **0**.
- Duplicate groups spanning `src1`'s own Train/Valid/Test folders: **523**
  → those source splits overlap and are **ignored**.
- Duplicate groups with **different** labels: **5** (11 files; e.g. `brogue` ×2 +
  `boat_shoe` ×1 identical bytes).
- `src2` duplicates: 2 pairs, both `boot` (4 files).
- Class counts after exact dedup (before manual review): `ballet_flat` 2,436,
  `boat_shoe` 2,370, `boot` 4,998, `brogue` 2,074, `clog` 2,559, `sandal` 5,000,
  `sneaker` 2,591 → **22,028**.

Contact-sheet observation (documented, not fixed automatically): `src1 Ballet
Flat` contains some strappy sandals, block-heel/ankle-strap shoes and a shop-rack
image; `src2 Boot` is clean (a few heeled ankle boots are borderline).

---

## Step 2 — Export a local review pack

**Script:** `scripts/02_export_review_pack.py`
(was `kaggle_export_review_pack.py`)

Why: `/kaggle/input` is read-only — images can't be deleted on Kaggle. Instead
the class images are zipped once for a **local** review. The class of each image
comes from `/kaggle/working/split/train.csv` + `val.csv` if they exist (run
Step 4 first); otherwise it discovers the class images from `/kaggle/input`
directly.

**Output:** `/kaggle/working/review_pack/review_pack.zip` (~300 MB, 22,023
images in the run actually used, after the draft split):

```
review_pack.zip
├── images/<class>/<file>     # every class image; folder name = label
├── files.csv                 # zip_path, rel, class_name  (maps picture → source rel)
└── manifest.csv              # rel, class_name, split, source
```

> Note: the pack built for the real review came from the draft split (22,023
> images = 22,028 deduped − 5 conflict copies). The final split is built after
> the review, in Step 4.

A deprecated variant `scripts/deprecated_review_label_noise_sheets.py` (sheet
images of every class, 87+ sheets/class) was tried first and abandoned as
unusable — kept for the record only.

---

## Step 3 — Local review → `data/label_overrides.csv`

1. `review_pack.zip` is downloaded and extracted on the author's PC — into the
   folder that also contains `files.csv` (the script requires `files.csv` and
   `images/` in the same folder).
2. Wrongly labelled pictures are **deleted** in Explorer from `images/<class>/`
   (folder name = the label the image is used with). No relabelling.
3. Local script turns the deletions into an override list:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\03_build_overrides_from_deletions.ps1 `
  -Folder "C:\path\to\extracted review_pack" `
  -Out shoe_classification_project\data\label_overrides.csv
```

(`scripts/03_build_overrides_from_deletions.py` is the Python twin.)

It compares `files.csv` with what is still on disk: every image that is **gone**
becomes an `exclude` row. Safety: refuses to run if >50% of the pack is missing
(incomplete extraction). It writes **UTF-8 without BOM** (see step 4 note).

**Output:** `data/label_overrides.csv` — columns `rel, action, new_class, note,
origin_class`. All 559 rows are `exclude`.

**Result: 559 excluded images**

| Class | Excluded |
|---|---:|
| `ballet_flat` | 45 |
| `boat_shoe` | 244 |
| `brogue` | 182 |
| `clog` | 88 |
| `boot`, `sandal`, `sneaker` | 0 |
| **Total** | **559** |

The override file is a **visible, auditable list** — the source image files are
never modified. It is committed to the repo (`data/label_overrides.csv`).

---

## Step 4 — Build the final train/validation split

**Script:** `scripts/04_build_trainval_split.py`
(was `kaggle_build_trainval_split.py`; run in Kaggle)

Run with the override file available. The script looks for
`label_overrides.csv` in, in order:
`/kaggle/working/label_overrides.csv` → `/kaggle/working/input/label_overrides.csv`
→ any `/kaggle/input/**/label_overrides.csv` (e.g. as a Kaggle dataset
`/kaggle/input/datasets/<owner>/<slug>/label_overrides.csv`).

It applies, in this order:

1. map source classes → 7 project classes; drop `src2` `Shoe` (5,000);
2. apply `label_overrides.csv` `exclude` rows → −559;
3. ignore `src1`'s own Train/Valid/Test folders (use the file list only);
4. SHA-256 exact dedup on the post-override pool (keep lowest `rel` path);
5. drop whole groups whose identical bytes carry different labels (5 groups);
6. stratified 80/20 split per class, seed **5113**.

**Run log (as printed on Kaggle):**

```
discovering images ...
found 28715 images
mapped to project classes: 23715 | dropped 'Shoe': 5000 | unmapped: 0
label overrides file: /kaggle/working/label_overrides.csv -> 559 rows
label overrides applied: 559 excluded, 0 relabelled (from 559 rows)
hashing 23156 images ...
exact dedup: ... -> kept ..., ... duplicate copies dropped
split (seed 5113): train 17214 | val 4304
```

**`split_summary.json` (final numbers):**

| Field | Value |
|---|---:|
| seed | 5113 |
| val_fraction | 0.20 |
| total_found | 28,715 |
| used_after_mapping | 23,715 |
| manual_overrides_excluded | 559 |
| manual_overrides_relabelled | 0 |
| dropped_shoe_class | 5,000 |
| dropped_unmapped | 0 |
| dropped_duplicate_copies | 1,627 |
| dropped_cross_class_conflict_files | 11 |
| final_total | **21,518** |
| train_total | **17,214** |
| val_total | **4,304** |

**Per-class final counts:**

| Class | Raw | Excluded | Final | Train | Val | Val % |
|---|---:|---:|---:|---:|---:|---:|
| `ballet_flat` | 2,597 | 45 | 2,390 | 1,912 | 478 | 20.0 % |
| `boat_shoe` | 2,736 | 244 | 2,165 | 1,732 | 433 | 20.0 % |
| `boot` | 5,000 | 0 | 4,998 | 3,998 | 1,000 | 20.0 % |
| `brogue` | 2,692 | 182 | 1,905 | 1,524 | 381 | 20.0 % |
| `clog` | 2,924 | 88 | 2,470 | 1,976 | 494 | 20.0 % |
| `sandal` | 5,000 | 0 | 5,000 | 4,000 | 1,000 | 20.0 % |
| `sneaker` | 2,766 | 0 | 2,590 | 2,072 | 518 | 20.0 % |
| **Total** | **23,715** | **559** | **21,518** | **17,214** | **4,304** | **20.00 %** |

**Independent verification of `data/train.csv` + `data/val.csv`**
(Node script, re-checked after download):

| Check | Result |
|---|---|
| rows | 17,214 + 4,304 = 21,518 |
| unique `rel` | 21,518 |
| duplicate SHA-256 inside the split | **0** |
| SHA-256 overlap train ↔ val | **0** |
| excluded `rel` appearing in the split | **0** (of 559) |
| classes present in both splits | 7 / 7 |
| `labeled_test_set` paths in either file | 0 |
| val share | 20.00 % overall; 20.00–20.01 % per class (rounding) |

---

## Files in the repository produced by the pipeline

| File | Rows | What |
|---|---:|---|
| `data/label_overrides.csv` | 559 | manual excludes (from Step 3) |
| `data/train.csv` | 17,214 | `rel, source, source_class, project_class, sha256` |
| `data/val.csv` | 4,304 | same columns |
| `data/split_summary.json` | — | seed, counts, rules |
| `data/cleaning_report.csv` | 7 | per class × source: before, after_dedup, train, val, dropped_dup |
| `data/test_labels.csv` | 209 | phone test labels (Phase 1) |
| `data/test_manifest.csv` | 209 | phone test manifest with SHA-256 (Phase 1) |

`rel` in `train.csv`/`val.csv` is relative to `/kaggle/input`:
`datasets/<owner>/<dataset>/<source folder>/…`. The training notebook resolves
`/kaggle/input/<rel>`.

`sources` → after overrides and dedup: `src1_shoes13k` supplies `ballet_flat`,
`boat_shoe`, `brogue`, `clog`, `sneaker`; `src2_shoe_sandal_boot` supplies
`boot`, `sandal` only.

---

## Step 5 (done) - Training, validation, phone-test evaluation

Done: runs T01-T02, E01-E06 (experiment 1, main reported results) and
E07-E12 (experiment 2, exploratory phone-test numbers). See README §11, §14.2,
§14.3, §14.3b and `docs/training_pipeline.md`. The frozen phone test set
(`test-set-v1`) was evaluated once for experiment 1 and never used for
training, tuning or threshold selection.

---

## Reproducing everything

1. Create a Kaggle notebook and add both datasets with **+ Add Input**.
2. Paste `scripts/01_audit_public_data.py` → run (audit outputs).
3. (Optional) `scripts/04_build_trainval_split.py` → draft split (no overrides yet).
4. `scripts/02_export_review_pack.py` → download `review_pack.zip` → extract locally.
5. Delete mislabelled pictures; run `scripts/03_build_overrides_from_deletions.ps1`
   → `data/label_overrides.csv`.
6. Upload `label_overrides.csv` to the notebook (`/kaggle/working/label_overrides.csv`
   or as a Kaggle dataset — the script finds it).
7. Re-run `scripts/04_build_trainval_split.py` → final `train.csv`, `val.csv`,
   `split_summary.json`, `cleaning_report.csv` → copy into `data/`.

The two dataset versions were taken on 2026-12-20 (see `docs/data_sources.md`).
