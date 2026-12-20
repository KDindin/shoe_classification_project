# Public Training Data Sources — Audit (Phase 2)

All numbers below come from `scripts/01_audit_public_data.py` run on Kaggle CPU against
the two public datasets added through **+ Add Input** (full run record:
[`docs/data_pipeline.md`](data_pipeline.md)). Raw data are mounted
read-only at `/kaggle/input` and are **never committed to this repository**.

## 1. Sources

| ID | Kaggle dataset | Author | Classes (raw) | Images | Licence |
|---|---|---|---:|---:|---|
| `src1_shoes13k` | [Shoes Classification Dataset \| 13k Images](https://www.kaggle.com/datasets/utkarshsaxenadn/shoes-classification-dataset-13k-images) | utkarshsaxenadn | 5: Ballet Flat, Boat, Brogue, Clog, Sneaker | 13,715 | CC0: Public Domain |
| `src2_shoe_sandal_boot` | [Shoe vs Sandal vs Boot Dataset \| 15k Images](https://www.kaggle.com/datasets/hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images) | hasibalmuzdadid | 3: Shoe, Sandal, Boot | 15,000 | Data files © Original Authors (no explicit open licence) |

- Accessed: 2026-12-20 (Kaggle notebook, audit run).
- `src1` is split on disk into `Train/`, `Valid/`, `Test/` sub-folders per class.
- `src2` is 136 × 102 px JPEGs, one folder per class.
- Both dataset folders live under `/kaggle/input/datasets/<owner>/<dataset>/…`.

## 2. Class mapping used

| Source | Source class | → Project class | Used |
|---|---|---|---:|
| `src1_shoes13k` | Ballet Flat | `ballet_flat` | yes |
| `src1_shoes13k` | Boat | `boat_shoe` | yes |
| `src1_shoes13k` | Brogue | `brogue` | yes |
| `src1_shoes13k` | Clog | `clog` | yes |
| `src1_shoes13k` | Sneaker | `sneaker` | yes |
| `src2_shoe_sandal_boot` | Sandal | `sandal` | yes |
| `src2_shoe_sandal_boot` | Boot | `boot` | yes |
| `src2_shoe_sandal_boot` | Shoe | — | **no** (generic class, dropped by design) |

Rule: the generic `Shoe` class is never mapped onto a specific project class.
The 5,000 `Shoe` images are ignored.

## 3. Counts before any cleaning

| Source | Source class | Images |
|---|---|---:|
| `src1_shoes13k` | Ballet Flat | 2,597 |
| `src1_shoes13k` | Boat | 2,736 |
| `src1_shoes13k` | Brogue | 2,692 |
| `src1_shoes13k` | Clog | 2,924 |
| `src1_shoes13k` | Sneaker | 2,766 |
| `src2_shoe_sandal_boot` | Boot | 5,000 |
| `src2_shoe_sandal_boot` | Sandal | 5,000 |
| `src2_shoe_sandal_boot` | Shoe | 5,000 (excluded) |
| **Total in /kaggle/input** | | **28,715** |
| **Used after dropping `Shoe`** | | **23,715** |

File checks: 28,715 imaged files, **0 broken** (`ok = True` for every file).

## 4. Exact duplicates (SHA-256)

| Metric | Value |
|---|---:|
| Duplicate groups (same SHA-256) | 1,354 |
| Files involved | 3,041 |
| Excess copies (removed if keeping one per hash) | 1,687 |
| Groups within one source | 1,354 / 1,354 |
| Groups spanning both sources | **0** |
| Groups spanning `src1` splits (Train/Valid/Test) | **523** |
| Groups with the same project class | 1,349 |
| Groups with **different** project classes | **5** |

- `src1` ships its own `Train/Valid/Test` folders that **overlap heavily** — the
  same file appears in more than one of its splits (523 groups). Those source
  splits are therefore unusable as-is and are ignored; a new split is built
  (see `docs/data_cleaning.md`).
- `src2` has only **2 duplicate pairs**, both `boot` (4 files removed).
- 5 groups (11 files) have different labels — data-label noise (see §6).

## 5. Class counts after exact dedup (`class_counts.csv`)

| Project class | Raw (mapped) | After exact dedup |
|---|---:|---:|
| `ballet_flat` | 2,597 | 2,436 |
| `boat_shoe` | 2,736 | 2,370 |
| `boot` | 5,000 | 4,998 |
| `brogue` | 2,692 | 2,074 |
| `clog` | 2,924 | 2,559 |
| `sandal` | 5,000 | 5,000 |
| `sneaker` | 2,766 | 2,591 |
| **Total** | **23,715** | **22,028** |

> After exact dedup, `src1` contributes 12,030 images and `src2` 9,998.
> This table is the **audit stage (before the manual review)**. The final set after
> the 559 manual excludes is 21,518 images — see `docs/data_cleaning.md` §2.

## 6. Quality notes from contact-sheet inspection

Contact sheets (`sample_sheet_<source>__<class>.png`, 30 random images each):

- `src1 Ballet Flat`: mostly ballet flats, but visible contamination —
  strappy sandals, block-heel/ankle-strap shoes, a **shop rack with many shoes of
  different types**, a few high-heel/wedge candidates.
- `src2 Boot`: mostly clean boots; a few ankle boots with a narrower definition
  (e.g. heeled ankle boots) may overlap with `brogue`/`clog` in the phone set.

**Label noise in the public data is a known issue** (the datasets are web-scraped).
It is documented, not silently "fixed":
- the 5 cross-class duplicate groups are dropped entirely (see `docs/data_cleaning.md` §3);
- a manual review of the class images produced 559 `exclude` rows
  (`data/label_overrides.csv`: ballet_flat 45, boat_shoe 244, brogue 182, clog 88)
  which the split script applies before dedup;
- no re-labelling of thousands of public images is performed; the remaining
  error causes are listed in the final failure analysis.

Final post-review numbers: 23,715 mapped → −559 manual excludes → −1,627 duplicate
copies → −11 conflict-group files → **21,518** images (17,214 train / 4,304 val).
See `docs/data_cleaning.md` §2.

## 7. Leakage rules applied

1. Exact duplicates are collapsed by SHA-256 before splitting (keep one copy).
2. `src1`'s own `Train/Valid/Test` split is ignored (overlapping) — one stratified
   split is created from the deduplicated pool.
3. No `labeled_test_set/` phone photo ever enters training or validation.
4. Near-duplicate review on the training data is done with image similarity
   (optional, Phase 2) and any near-duplicate group is kept in one split.

## 8. Licence and storage

| | src1 | src2 |
|---|---|---|
| Licence | CC0: Public Domain | Data files © Original Authors |
| Redistribute in repo? | No | No |
| Raw data location | `/kaggle/input` (read-only, not committed) | same |

Raw datasets are not copied to GitHub. The repository contains the mapping,
the cleaning script and the cleaning report; anyone can re-download both
datasets from Kaggle and reproduce the split.

### 8.1 Experiment 2 — third source `src3_noobyogi_shoe`

Added after the experiment-1 evaluation (decision D36) for the two classes that
experiment 1 could only learn from the tiny `src2` thumbnails. It is used only
in experiment 2 (`data/*_v2.csv`, `configs/dataset_v2.yaml`); the experiment-1
split files are unchanged.

| ID | Kaggle dataset | Author | Classes (raw) | Licence |
|---|---|---|---|---|
| `src3_noobyogi_shoe` | [shoe-dataset](https://www.kaggle.com/datasets/noobyogi0100/shoe-dataset) | noobyogi0100 | 6: boots, sandals, flip_flops, loafers, sneakers, soccer_shoes | CC0 |

- Access: 2026-12-20, Kaggle notebook, dataset added via **+ Add Input**; mounted
  at `/kaggle/input/datasets/noobyogi0100/shoe-dataset/`.
- Layout: `shoeTypeClassifierDataset/training/<class>/image*.jpg` and
  `shoeTypeClassifierDataset/validation/<class>/image*.jpg` — the dataset ships
  its own training/validation folders. Both are scanned; the dataset's own
  split is **not** used (a new 80/20 split is drawn, seed 5113, §7 of
  `docs/data_cleaning.md`). The class folders exist under both folders, so the
  scan reports each class folder twice.
- Only two classes are used: `boots` → `boot`, `sandals` → `sandal`.
  `flip_flops`, `loafers`, `sneakers`, `soccer_shoes` are ignored (decision
  D36: no extra classes).
- Licence: CC0; raw data are not committed (same rule as `src1` / `src2`).
- Citation: noobyogi0100 (2026-.). *shoe-dataset*. Kaggle.
  https://www.kaggle.com/datasets/noobyogi0100/shoe-dataset (accessed 2026-12-20).

Counts of the two used classes (script `scripts/05_add_new_source.py`,
`data/split_summary_v2.json`, `data/new_source.csv`):

| Step | Total |
|---|---:|
| Images found in the dataset folders | 598 |
| Broken / unreadable | 0 |
| Exact duplicates inside the new source (same class, lowest `rel` kept) | −12 |
| Cross-class conflicts (same bytes, different label) | 0 |
| Duplicate of a v1 SHA-256 / `rel` | 0 |
| Overlap with phone-test hashes | 0 |
| **Kept** (`data/new_source.csv`, 586 rows) | **586** (293 `boot` + 293 `sandal`) |
| → train (80 %, seed 5113) | 468 (234 + 234) |
| → val (20 %, seed 5113) | 118 (59 + 59) |

The script prints the found count as a total only; the per-class count before
cleaning is not recorded (the kept count is 293 per class).

Image properties of the kept rows (`data/new_source.csv`, width × height):
213–4,100 px wide × 225–4,200 px high, median 870 × 1,000, median aspect ratio
0.97 (roughly square); file types `.jpg` 202, `.jpeg` 378, `.png` 6; folders
`training/` 494, `validation/` 92. In contrast, `src2` is 136 × 102 px
(4:3) and the phone photos are 4,000 × 1,848 px (2.16:1).

## 9. Citation / access record

- utkarshsaxenadn (2023–…). *Shoes Classification Dataset \| 13k Images*.
  Kaggle. https://www.kaggle.com/datasets/utkarshsaxenadn/shoes-classification-dataset-13k-images
- hasibalmuzdadid (2023–…). *Shoe vs Sandal vs Boot Dataset \| 15k Images*.
  Kaggle. https://www.kaggle.com/datasets/hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images
- Access date: 2026-12-20. Version number: see Kaggle dataset page
  (`currentVersionNumber` at access time).
