# Decisions Log

Chronological record of every decision taken in the project — what was chosen,
why, and where it is recorded. Useful for the report's methodology section and
the defence slides ("why did you do X?").

| # | Date | Decision | Why / evidence | Where recorded |
|---:|---|---|---|---|
| D01 | 2026-12-14 | Project option: **A — "Can you trust your model outside the lab?"** (domain shift + calibration + selective prediction) | Course assignment | README §1–§2 |
| D02 | 2026-12-16 | **Test set first**: own phone photos; 7 classes; one class per photo; folder = label | Plan §4: test set frozen before any training | README §5; `docs/labeling_guidelines.md` |
| D03 | 2026-12-19 | Test set labelled 209 images (≥ 200 required); `image_id` P001–P209 ordered by EXIF capture time | hard requirement met | `data/test_labels.csv`, `data/test_manifest.csv` |
| D04 | 2026-12-19 | Class imbalance in the test set accepted (boot 64 … sandal 10); no forced relabeling; **macro-F1** is the main metric | plan: a class is never forced; macro-F1 weights classes equally | README §5.2 |
| D05 | 2026-12-20 | Near-duplicate review and privacy review of the test set done; **4 cropped copies kept as-is** (`cropped_copy = yes`) | decision taken by the author after review | `docs/test_set_freeze.md`; README §5.4 |
| D06 | 2026-12-20 | **Test set frozen**: commit `771abfa`, annotated tag `test-set-v1`; fresh-clone check = 209 files, 0 hash mismatches | freeze before training; never evaluated during development | `docs/test_set_freeze.md` |
| D07 | 2026-12-20 | Public training data = **src1 (13k) + src2 (15k) Sandal + Boot only**; drop src2 `Shoe` (5,000) | generic "Shoe" label is never mapped to a specific class | README §6; `docs/data_sources.md` |
| D08 | 2026-12-20 | Licences: src1 CC0 Public Domain; src2 "Data files © Original Authors" (no explicit licence) → **training use inside Kaggle only, raw data never redistributed**; both cited | plans §6; licence text on the Kaggle pages | `docs/data_sources.md` §8–§9 |
| D09 | 2026-12-20 | **`src1`'s own Train/Valid/Test split is ignored** | 523 duplicate groups span these folders → leakage if used | `docs/data_sources.md` §4; `docs/data_pipeline.md` Step 1 |
| D10 | 2026-12-20 | Exact duplicates collapsed by **SHA-256**, keep one copy (lowest `rel` path) | 1,354 groups / 1,687 excess copies (on the full pool) | `docs/data_cleaning.md` §3 |
| D11 | 2026-12-20 | **5 cross-class duplicate groups dropped entirely** (same bytes, different labels) | no guessing; small loss (11 files) | `docs/data_cleaning.md` §3 |
| D12 | 2026-12-20 | Label noise in the web-scraped data is **documented, not silently fixed** | plan §4.5/§13: preserve annotation history | `docs/data_cleaning.md` §4 |
| D13 | 2026-12-20 | Review of training images done **locally via a review-pack zip** (download → delete in Explorer → local PS script → override CSV) | `/kaggle/input` is read-only; the earlier contact-sheet method (87+ sheets/class) was abandoned as unusable | `docs/data_pipeline.md` Step 2–3; `scripts/deprecated_review_label_noise_sheets.py` |
| D14 | 2026-12-20 | Review is **delete-only** (`exclude` rows); no relabelling | author's choice; plan only requires excluding wrong images | `data/label_overrides.csv` |
| D15 | 2026-12-20 | Overrides kept as a **visible override list** (`data/label_overrides.csv`, 559 excludes), applied by the split script before dedup — no source image edited | audit trail; plan §6 | `docs/data_pipeline.md` Step 3 |
| D16 | 2026-12-20 | Split: **stratified 80/20 per class, seed 5113**; same split for every experiment | plan §6.3 | `data/split_summary.json`; `docs/data_pipeline.md` Step 4 |
| D17 | 2026-12-20 | Final dataset: **21,518 images — 17,214 train / 4,304 val** | Steps 1 + 4 numbers | `data/split_summary.json`, `data/train.csv`, `data/val.csv` |
| D18 | 2026-12-20 | Override file written **UTF-8 without BOM**; reader uses `utf-8-sig` anyway | PowerShell `Export-Csv` adds a BOM which made Python see `\ufeffrel` and skip all rows | `scripts/03_…ps1`, `scripts/04_…py` |
| D19 | 2026-12-20 | Test-set images are **never** used for training/augmentation/validation/tuning/threshold/temperature; evaluated once at the end | plan §4.5, §6.2 | README §5.7 |

## Still open / pending

- Training code (`src/`, `configs/`): models (scratch CNN + ResNet-18), preprocessing, seeds 42/123/2026 — not started.
- Calibration (temperature scaling on validation only) and selective prediction — not started.
- Near-duplicate (perceptual) check on the training data — optional, not done (only exact SHA-256 dedup was done).
- Pretrained weight identifier and pinned library versions — to record when training starts.
