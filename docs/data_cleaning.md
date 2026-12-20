# Data Cleaning and Train/Validation Split

**Full step-by-step run record (script, inputs, outputs, printed numbers):**
[`docs/data_pipeline.md`](data_pipeline.md). This file is the summary of the
cleaning **rules and results**.

Source of numbers: `scripts/01_audit_public_data.py` (Phase 2 audit) and
`scripts/04_build_trainval_split.py` (split), both run on Kaggle CPU with the two
public datasets added via **+ Add Input**. Raw data stay in `/kaggle/input` and
are not committed.

## 1. Rules applied (in order)

| # | Rule | Effect |
|---:|---|---:|
| 1 | Keep only mapped classes; drop `src2` `Shoe` | −5,000 → 23,715 |
| 2 | Manual review: `data/label_overrides.csv` (`exclude` rows) | −559 → 23,156 |
| 3 | Ignore `src1`'s own `Train/Valid/Test` folders | 523 duplicate groups span these splits (leakage if used) |
| 4 | Exact duplicate collapse by SHA-256 (keep lowest `rel` path) | −1,627 copies |
| 5 | Drop whole groups whose identical bytes carry **different** labels | −11 files (5 groups) |
| 6 | Stratified 80/20 per class, seed **5113** | 21,518 → 17,214 train / 4,304 val |

No image was relabelled. No phone-test image enters any split.

## 2. Final counts (from `split_summary.json` / `cleaning_report.csv`)

| Project class | Raw (mapped) | Manual excludes | After dedup + conflicts | Train (80%) | Val (20%) |
|---|---:|---:|---:|---:|---:|
| `ballet_flat` | 2,597 | 45 | 2,390 | 1,912 | 478 |
| `boat_shoe` | 2,736 | 244 | 2,165 | 1,732 | 433 |
| `boot` | 5,000 | 0 | 4,998 | 3,998 | 1,000 |
| `brogue` | 2,692 | 182 | 1,905 | 1,524 | 381 |
| `clog` | 2,924 | 88 | 2,470 | 1,976 | 494 |
| `sandal` | 5,000 | 0 | 5,000 | 4,000 | 1,000 |
| `sneaker` | 2,766 | 0 | 2,590 | 2,072 | 518 |
| **Total** | **23,715** | **559** | **21,518** | **17,214** | **4,304** |

Notes on the table:
- "Manual excludes" = `exclude` rows in `data/label_overrides.csv` from the local
  review (559 total; 0 relabel). The split script applies the override list before
  hashing/dedup, so an excluded copy never takes part in dedup.
- Dedup in the split script runs on the **post-override** pool of 23,156:
  `dropped_duplicate_copies` 1,627 + `dropped_cross_class_conflict_files` 11 →
  21,518 final. (The audit saw 1,687 excess copies on the full 23,715 pool; the
  gap — 60 — is consistent with some of the 559 excluded files having been
  duplicate copies that were already gone.)
- After dedup + conflict removal the per-class totals equal `split_summary.json`
  `per_class[*].total`.
- Independent verification of `train.csv` + `val.csv`: 17,214 + 4,304 = 21,518 rows;
  21,518 unique `rel`; **0 duplicate SHA-256 hashes**; **0 hash overlap between
  train and val**; no excluded `rel` appears in either split; every class is
  present in both splits.
- Validation share: exactly **20.00 %** overall (per-class 20.00–20.01 % by rounding).

### 2.1 Near-duplicates and groups (what was and was not done)

- **Exact** duplicates only: SHA-256 across both sources; identical bytes with
  conflicting labels are dropped as a group (§3).
- **Perceptual near-duplicates were not grouped** (plan §6.2 optional item): no
  image-similarity search (pHash / embedding) was run on the training pool and no
  "same product listing / same item" groups were built. Consequence: a repeated
  product photo (re-encoded, resized or a different shot of the same item) can
  exist in both train and val; the split was therefore drawn as a simple
  stratified 80/20 without group awareness. This is a known limitation of the
  validation numbers (README §16); it was not added later because it would
  change the split every experiment is based on.
- **`src1`'s own `Train/Valid/Test` split was ignored** (523 duplicate groups span
  those folders → leakage).
- **Test set:** near-duplicate review (burst shots, repeated views of the same
  physical shoe) was done manually before the freeze; nothing was removed
  (README §5.4). The same physical shoe can appear in several test photos
  (e.g. P015 / P016); the paired bootstrap resamples photos, not shoes.
- **Experiment 2 new source (`src3`):** exact duplicates inside the new source
  were dropped (12); no perceptual near-duplicate grouping was done there either
  (§7).

## 3. Duplicates (audit)

| Metric | Value |
|---|---:|
| Duplicate groups (same SHA-256) | 1,354 |
| Files involved | 3,041 |
| Excess copies removed | 1,687 |
| Within `src1_shoes13k` | 1,354 groups |
| Across both sources | **0** |
| `src2` duplicates | 2 pairs (boot), 4 files |
| Groups spanning `src1` Train/Valid/Test | 523 |
| Same-class groups | 1,349 |
| **Cross-class groups** | **5** |

Cross-class groups (same image bytes, two different source labels):

| Group size | Labels involved |
|---:|---|
| 3 | brogue (Train ×2), boat_shoe (Valid ×1) |
| 2 | ballet_flat, clog |
| 2 | ballet_flat, clog |
| 2 | clog, sneaker |
| 2 | boat_shoe, sneaker |

## 4. Label noise and manual overrides

Contact sheets (`sample_sheet_*.png`, 30 random images per source-class) show:

- `src1 Ballet Flat`: contains strappy sandals, block-heel/ankle-strap shoes and at
  least one shop-rack image with mixed shoe types.
- `src2 Boot`: clean; a few heeled ankle boots are borderline with `clog`/`brogue`.

These are web-scraped datasets; perfect labels are not achievable. Obvious label
errors seen during review are removed/corrected through a **visible override file**
— never by editing images or rewriting source folders.

### How to delete wrongly labelled public images (local review + override list)

`/kaggle/input` is read-only, so public images cannot be edited in place on
Kaggle. The fix is a visible **override list** (`data/label_overrides.csv`) that
`scripts/04_build_trainval_split.py` applies before dedup and the split: every
`exclude` row removes that image; nothing else changes.

Workflow (delete-only; no relabelling required) — scripts live in `scripts/`:

1. **Kaggle** — run `scripts/02_export_review_pack.py` (if
   `/kaggle/working/split/train.csv`/`val.csv` from the split script exist it
   uses them; otherwise it discovers the class images from `/kaggle/input`
   directly). It writes a single `/kaggle/working/review_pack/review_pack.zip`
   (~300 MB):
   - `images/<class>/<file>` — the class images (folder name = label)
   - `files.csv` — `zip_path,rel,class_name` (maps each picture to its source `rel`)
   - `manifest.csv` — `rel,class_name,split,source`
2. **Download** `review_pack.zip`, extract it on your PC.
3. **Delete** the mislabelled pictures from `images/<class>/` in Explorer
   (folder name shows the label; you can sort by name or preview thumbs).
4. **Locally** run the PowerShell script (no Python needed on Windows):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\03_build_overrides_from_deletions.ps1 `
     -Folder "C:\path\to\review_pack" -Out shoe_classification_project\data\label_overrides.csv
   ```
   It compares `files.csv` with the files still on disk: every missing picture
   becomes an `exclude` row. (A Python twin `scripts/03_build_overrides_from_deletions.py`
   does the same.) It refuses to run if >50% of the pack is missing (incomplete extraction).
5. **Upload** `data/label_overrides.csv` to the Kaggle notebook
   (Files pane → Upload, so it lands at `/kaggle/working/label_overrides.csv`; the
   split script also checks `/kaggle/working/input/` and any
   `/kaggle/input/**/label_overrides.csv`, e.g. a Kaggle dataset), and **re-run
   the split script**. The printed line `label overrides applied: N excluded …`
   confirms it.
6. Commit `data/label_overrides.csv`; the re-run split CSVs are the new data
   version.

> Note: the override file must be UTF-8; the local PS script writes it without a
> BOM and the split script's reader uses `utf-8-sig`, so a BOM'd copy (e.g. from
> PowerShell `Export-Csv`) is handled too.

Override file format (`data/label_overrides.csv`):

```csv
rel,action,new_class,note,origin_class
datasets/.../Ballet Flat/Ballet Flat-Train (567).jpeg,exclude,,deleted locally during label review,ballet_flat
```

`relabel` rows (`relabel,<class>`) are still supported by the script but are not
needed for this review.

Rules for overrides (kept honest):

- Only **visually confirmed** errors are recorded, with a short note.
- Overrides are a visible, auditable list — no source image is modified.
- The override file is part of the dataset version; the split script counts
  excluded/relabelled images in `split_summary.json`.
- Relabelling must never be based on model predictions (plan §13); it is a
  human review decision made before training.
- Reviewing all 22,000 images is not required: the pack lets you delete the
  obvious errors you find; state the limitation.

## 5. Split file format

`data/train.csv` and `data/val.csv`:

```csv
rel,source,source_class,project_class,sha256
datasets/utkarshsaxenadn/.../Shoes Dataset/Train/Ballet Flat/xxx.jpeg,src1_shoes13k,Ballet Flat,ballet_flat,<sha256>
```

`rel` is relative to `/kaggle/input`, so the training notebook resolves
`/kaggle/input/<rel>`. `split_summary.json` records the seed, per-class counts and
the rule list.

## 6. Reproducing

See `docs/data_pipeline.md` ("Reproducing everything"). In short:

1. Kaggle notebook → **+ Add Input** both datasets.
2. Run `scripts/01_audit_public_data.py` (audit outputs).
3. Run `scripts/02_export_review_pack.py` → local review → `scripts/03_build_overrides_from_deletions.ps1`
   → `data/label_overrides.csv` (optional; skip → no manual excludes).
4. Run `scripts/04_build_trainval_split.py` → outputs under `/kaggle/working/split/`.
5. Download `train.csv`, `val.csv`, `split_summary.json`, `cleaning_report.csv`
   into the repo `data/` folder and commit them.

## 7. Experiment 2 — v2 split (new `boot` / `sandal` source)

Experiment 2 (decision D35–D41) adds the third source `src3_noobyogi_shoe`
(`noobyogi0100/shoe-dataset`, CC0; source details in `docs/data_sources.md` §8.1)
for the two classes that experiment 1 could only learn from the tiny `src2`
thumbnails. The experiment-1 files (`data/train.csv`, `data/val.csv`,
`data/split_summary.json`, `data/cleaning_report.csv`) are **not modified**; the
v2 split is written to new files. `data/label_overrides.csv` (the 559 manual
excludes) is **not** applied to the new source — it was built for the
experiment-1 review pack only.

Script: `scripts/05_add_new_source.py` (Kaggle notebook, three datasets added
via **+ Add Input**; `python scripts/05_add_new_source.py <repo>`). Outputs
under `/kaggle/working/split_v2/`, copied to `data/`:
`new_source.csv`, `train_v2.csv`, `val_v2.csv`, `split_summary_v2.json`,
`cleaning_report_v2.csv`.

### 7.1 Rules applied (in order)

| # | Rule | Effect |
|---:|---|---:|
| 1 | Use only `boots` → `boot` and `sandals` → `sandal` from the new dataset | 598 images found (before cleaning; 293 kept per class) |
| 2 | PIL verify; unreadable files dropped | 0 |
| 3 | Exact duplicates inside the new source (SHA-256, same class, lowest `rel` kept) | −12 → 586 (293 + 293) |
| 4 | Same bytes with different labels across the two classes: whole group dropped | 0 |
| 5 | Same SHA-256 or same `rel` as a v1 row | 0 |
| 6 | Phone-test hash present in the new rows | 0 |
| 7 | New images split 80/20 per class, seed 5113 | 234 train / 59 val per class |
| 8 | `boot` and `sandal`: old `src2` rows of the same class sampled (seed 5113 + class index) to the same count — old : new = 1 : 1 in train and in val | 234 `src2` + 234 `src3` train; 59 + 59 val |
| 9 | Other 5 classes copied from v1 unchanged | same rows, same order |

Delete-only; no relabelling; no phone-test image enters the split. The
`src2` sample for validation is drawn from the v1 validation rows (a subset of
them), the `src2` sample for training from the v1 training rows; the `src2`
counts in v2 (234 / 59) equal the `src3` counts in the same split.

### 7.2 v2 counts (`split_summary_v2.json` / `cleaning_report_v2.csv`)

| Project class | v1 train | v1 val | v2 train | v2 val | of which `src3` (train / val) | of which `src2` (train / val) |
|---|---:|---:|---:|---:|---:|---:|
| `ballet_flat` | 1,912 | 478 | 1,912 | 478 | — | — |
| `boat_shoe` | 1,732 | 433 | 1,732 | 433 | — | — |
| `boot` | 3,998 | 1,000 | 468 | 118 | 234 / 59 | 234 / 59 |
| `brogue` | 1,524 | 381 | 1,524 | 381 | — | — |
| `clog` | 1,976 | 494 | 1,976 | 494 | — | — |
| `sandal` | 4,000 | 1,000 | 468 | 118 | 234 / 59 | 234 / 59 |
| `sneaker` | 2,072 | 518 | 2,072 | 518 | — | — |
| **Total** | **17,214** | **4,304** | **10,152** | **2,540** | 468 / 118 | 468 / 118 |

- v2 = 12,692 rows (a subset of the v1 pool plus the 586 new rows).
- Checks on the downloaded files (all pass): 12,692 unique `rel` and hashes;
  no hash or `rel` in both splits; no phone-test hash; the 5 unchanged classes
  identical to v1; the `src2` rows are a subset of the v1 `src2` rows (train
  from v1 train, val from v1 val); all 586 `new_source.csv` rows appear in v2
  exactly once; `cleaning_report_v2.csv` totals equal the CSV row counts.
- `cleaning_report_v2.csv` columns: `class_name, source, v1_train, v1_val,
  new_avail, new_train, new_val, v2_train, v2_val`; for `src3` rows
  `v2_train` / `v2_val` equal `new_train` / `new_val`, for `src2` rows they
  are the `src2` part only (234 / 59).
- First run of the script wrote the class total into the `src2` rows'
  `v2_train` / `v2_val` columns (468 / 118 instead of 234 / 59); fixed in
  `scripts/05_add_new_source.py` and the report re-generated — the split CSVs
  were correct. Recorded in `experiments/notes.md`.

### 7.3 Reproducing the v2 split

1. Kaggle notebook → **+ Add Input** the two experiment-1 datasets **and**
   `noobyogi0100/shoe-dataset`; clone the repository to
   `/kaggle/working/shoe_classification_project`.
2. `python scripts/05_add_new_source.py /kaggle/working/shoe_classification_project`
   → `/kaggle/working/split_v2/`.
3. Copy the five files into `data/` and commit them.
