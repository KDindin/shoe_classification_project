# Shoe Classification Under Real-World Domain Shift

**Course:** DSSC5113 Final Project — Option A: *Can you trust your model outside the lab?*

**Status:** Complete (deliverables).
- **Done:** test set collected, labeled and frozen (`labeled_test_set/`, 209 images, tag `test-set-v1`); public training data audited, reviewed and split (**21,518 images: 17,214 train / 4,304 validation**, seed 5113, `data/`); training/evaluation code (`src/`, `configs/`, `demo.py`); code-test runs T01-T02 and training runs E01-E06 on the ~10,000-image subset (`experiments/`, `notebooks/02_step3_training.ipynb`); final phone-test evaluation once (`results/`, `predictions/`, `reports/figures/`) - §11; failure-analysis gallery (`reports/failure_gallery.csv`, `reports/figures/failure_gallery.png`) - §11.6; experiment 2 data (new `boot` / `sandal` source, v2 split `data/*_v2.csv`), training runs E07-E12 and their evaluation (`experiments/`, `results/`, `predictions/`, `notebooks/03_experiment2_new_source.ipynb`) - §11.5 (exploratory phone-test numbers); model weights published as GitHub Release `weights-v1` (12 checkpoints, links and SHA-256 in [`models/README.md`](models/README.md)); one-command demo tested on a phone photo (§14.4); report PDF (2 pages) and defense slides (5 slides) are kept locally for the submission and are not committed (decision D45).

---

## Contents

1. [Project goal](#1-project-goal)
2. [Research question](#2-research-question)
3. [Objectives](#3-objectives)
4. [Task definition — seven classes](#4-task-definition--seven-classes)
5. [Test dataset — own smartphone photographs](#5-test-dataset--own-smartphone-photographs)
6. [Public training data](#6-public-training-data)
7. [Splits and leakage prevention](#7-splits-and-leakage-prevention)
8. [Preprocessing](#8-preprocessing)
9. [Models](#9-models)
10. [Experiments, seeds and metrics](#10-experiments-seeds-and-metrics)
11. [Results](#11-results)
12. [Repository layout](#12-repository-layout)
13. [Environment and compute](#13-environment-and-compute)
14. [Commands](#14-commands)
15. [Privacy and data handling](#15-privacy-and-data-handling)
16. [Known limitations and risks](#16-known-limitations-and-risks)

### Documentation index

| File | What it holds (use for report / slides) |
|---|---|
| [`docs/data_pipeline.md`](docs/data_pipeline.md) | **Step-by-step record** of the public-data work: every script, input, output and printed number, in run order |
| [`docs/training_pipeline.md`](docs/training_pipeline.md) | Training / evaluation / comparison code: files, preprocessing, models, settings, outputs, verification performed |
| [`docs/data_sources.md`](docs/data_sources.md) | The Kaggle datasets: URLs, authors, licences, classes, audit counts, citations (experiment 1: `src1`, `src2`; §8.1: `src3` of experiment 2) |
| [`docs/data_cleaning.md`](docs/data_cleaning.md) | Cleaning rules, duplicates, label-noise handling, override workflow, final split counts; §7: experiment-2 v2 split (new `boot` / `sandal` source) |
| [`docs/decisions.md`](docs/decisions.md) | Dated decision log (D01–D41): what was chosen and why |
| [`docs/labeling_guidelines.md`](docs/labeling_guidelines.md) | Labeling rules used for the phone test set |
| [`docs/test_set_freeze.md`](docs/test_set_freeze.md) | Test-set freeze record (commit, tag, integrity check) |
| [`scripts/README.md`](scripts/README.md) | The pipeline scripts in run order |
| [`notebooks/README.md`](notebooks/README.md) | Completed Kaggle notebooks with run outputs (`01_step2_data_preparation.ipynb`, `02_step3_training.ipynb`) |

---

## 1. Project goal

Build a seven-class shoe image classifier on **public internet images** and measure how far its performance falls when it is evaluated on **real smartphone photographs** taken by the author. The project also asks whether the model can communicate its uncertainty — through probability calibration (temperature scaling) and selective prediction (abstaining when confidence is low).

The project is deliberately a study of *trustworthiness outside the lab*: the two data domains are kept strictly separate, all modelling decisions are made on public validation data only, and the phone-photo test set is evaluated once at the very end.

## 2. Research question

> **How much does shoe-classification performance decrease when models trained on public internet images are evaluated on real smartphone photographs, and can calibration and selective prediction help the models communicate uncertainty?**

### Hypothesis (written before any experiment)

- A fine-tuned pretrained **ResNet-18** is expected to outperform a **CNN trained from scratch** on the public-image validation set and on the independently collected phone-photo test set.
- Both models may perform worse on phone photographs because of differences in lighting, camera angle, background, image composition and image quality — i.e. **domain shift**.
- **Temperature scaling** (fitted on validation data only) may improve confidence calibration (lower ECE).
- **Selective prediction** may raise accuracy among accepted predictions while reducing the proportion of images for which the model predicts.

These are hypotheses, not assumed findings. The final report must describe what the experiments actually show, including results that contradict the hypotheses and at least one genuine negative result.

## 3. Objectives

1. **Test set first.** Collect, review, label and freeze a test set of **at least 200 of the author's own phone photographs** across the seven classes, before any training begins.
2. **Two models.** Train a compact **CNN from scratch** and fine-tune a pretrained **ResNet-18** (ImageNet weights) on public training data.
3. **Domain drop.** Evaluate both models on an in-distribution validation split and on the frozen phone-photo test set; quantify `domain drop = validation macro-F1 − phone-test macro-F1` with a 95% confidence interval.
4. **Calibration.** Assess calibration with **reliability diagrams and Expected Calibration Error (ECE)** before and after temperature scaling (temperature fitted on validation data only).
5. **Selective prediction.** Plot coverage against selective accuracy, choose the confidence threshold on validation data only, and report coverage and selective accuracy on the phone test set.
6. **Failure analysis.** Build a **failure gallery of at least 12 errors**, grouped by cause (lighting, camera angle/viewpoint, background/clutter, look-alike classes, label error).
7. **Robust comparison.** Run the main comparison with **at least three random seeds** and report the mean and spread of macro-F1.
8. **Deliverables.** Public GitHub repository (code, configs, pinned requirements, experiment log, saved predictions, own test set), a one-command inference demo, a 1–2 page PDF report and at most 5 defence slides.

## 4. Task definition — seven classes

Exact strings used in labels, configuration files, model outputs, plots and documentation:

| Class ID | `class_name`  | Definition / labeling guidance |
|---:|---|---|
| 0 | `ballet_flat` | Flat, ballet-inspired shoe |
| 1 | `boat_shoe`   | Boat shoe / deck shoe style |
| 2 | `boot`        | Boot, including the agreed range of boot heights |
| 3 | `brogue`      | Shoe identified by brogue-style decorative perforations and construction |
| 4 | `clog`        | Clog-style footwear |
| 5 | `sandal`      | Open sandal footwear |
| 6 | `sneaker`     | Athletic or casual sneaker |

### 4.1 Labeling rules

- Assign one image one class only.
- Label the footwear type shown — not the brand, colour, material or intended activity.
- If several shoes are visible and all belong to the same class, the image can be retained if the class is clear.
- If several different classes appear and it is unclear which is the main subject, mark the image for review or exclude it under a documented rule.
- If the shoe is too small, heavily occluded, blurred or ambiguous to label reliably, mark it for review or exclude it.
- Do not guess a class from a filename alone.
- Keep an audit trail for every excluded image and its reason.
- Resolve labeling disagreements consistently before freezing the test set.
- A class is never forced onto an image just to increase its count.

### 4.2 Ambiguous cases (how they are handled)

| Situation | Decision |
|---|---|
| One clearly visible shoe | **Include** |
| Several shoes of the same class | **Include** if the class is clear |
| Ordinary objects nearby; complex indoor/outdoor background; natural shadows or uneven lighting | **Usually include** — real background variation *is* the domain shift being studied |
| Multiple shoe classes, unclear main subject | Review or exclude |
| Shoe too small to identify | Exclude |
| Severe blur or corruption | Exclude |
| Partially occluded but identifiable | Review; include only if the label remains reliable |
| Cropped copy of an existing original | Prefer the original; retain the copy only if justified and documented |
| Face, address, document or other sensitive information | Create a privacy-safe derivative or exclude |

### 4.3 Labeled examples (test set)

The four photos below were labelled by applying the rules above. Each is a real test-set image (the `image_id` is in brackets; files are in `labeled_test_set/<class>/`).

| Photo | `image_id` | What makes it ambiguous | Rule applied → label |
|---|---|---|---|
| ![P015](labeled_test_set/sneaker/20261216_203555.jpg) | **P015** — `20261216_203555.jpg` | A gold sneaker-like shoe with a fur collar; could be read as a boot or a clog | Label the footwear type of the shoe itself: low cut, laces, thick rubber sole → **`sneaker`** (rule 2: type, not the material or the fur trim) |
| ![P016](labeled_test_set/sneaker/20261216_203559.jpg) | **P016** — `20261216_203559.jpg` | Same physical shoe as P015, shot again a few seconds later (close-up, another angle) | Kept as a separate test photo: both are valid single-shoe photos of the same class → **`sneaker`**; repeated views of the same shoe stay in the test set (§5.4) — the paired bootstrap resamples photos as indices, not shoes (§16) |
| ![P044](labeled_test_set/boat_shoe/20261216_204418.jpg) | **P044** — `20261216_204418.jpg` | Brown croc-embossed loafer with a moccasin-style stitched toe; could be read as a brogue or a clog | Moccasin-style stitched toe, low rubber sole, strap → **`boat_shoe`** (rule 2: label the style, not the pattern or brand) |
| ![P136](labeled_test_set/brogue/20261216_210923.jpg) | **P136** — `20261216_210923.jpg` | Brown lace-up ankle boot with brogue perforations; could be read as a `boot` | The brogue-style decorative perforations and construction define the class → **`brogue`** (class definition: brogue = shoe identified by brogue-style decorative perforations and construction; the height does not override the perforations) |

The full labeling guidelines are in `docs/labeling_guidelines.md`; the labels applied to the test set are in `data/test_labels.csv`.

## 5. Test dataset — own smartphone photographs

The test set consists **only** of the author's own real smartphone photographs. It contains no public-dataset images, no synthetic images, and no images used for training, validation, threshold selection or temperature fitting.

### 5.1 Labeled test set structure (`labeled_test_set/`)

The test set is the folder `labeled_test_set/`, organised into **one subfolder per class** (the exact class names from section 4). Each photo sits in the folder of the class assigned to it by manual labeling.

```text
labeled_test_set/
├── ballet_flat/    26 .jpg
├── boat_shoe/      20 .jpg
├── boot/           64 .jpg
├── brogue/         28 .jpg
├── clog/           25 .jpg
├── sandal/         10 .jpg
└── sneaker/        36 .jpg
```

Total: **209 images**, all JPEG (`.jpg`), ≈ 397.7 MB. Filenames are the original Samsung camera filenames (`20261216_HHMMSS.jpg`); no file was renamed.

### 5.2 Verified inventory of `labeled_test_set/`

Counts below were produced by reading every file directly (JPEG header, EXIF, SHA-256), not estimated.

| Class | Images | Share |
|---|---:|---:|
| `boot` | 64 | 30.6 % |
| `sneaker` | 36 | 17.2 % |
| `brogue` | 28 | 13.4 % |
| `ballet_flat` | 26 | 12.4 % |
| `clog` | 25 | 12.0 % |
| `boat_shoe` | 20 | 9.6 % |
| `sandal` | 10 | 4.8 % |
| **Total** | **209** | **100 %** |

| Property | Value |
|---|---|
| Files | 209 |
| Format / extension | JPEG / `.jpg` (all 209 readable; complete JPEG streams) |
| Color mode | RGB |
| Camera (EXIF Make / Model) | samsung / Galaxy S23 FE (all 209) |
| Capture date (EXIF) | 2026-12-16, 20:27:25 – 21:42:29 |
| Resolution | 4000 × 1848 for 204 images; 5 non-standard: 1479 × 720, 1848 × 2049, 1393 × 3981, 1593 × 3962, 1848 × 3185 |
| EXIF metadata present | 209 / 209 |
| GPS metadata present | 0 |
| Exact duplicates (same SHA-256) | 0 |
| Same filename in two classes | 0 |
| Shared capture timestamps (EXIF) | 0 |

### 5.3 Integrity checks

| Check | Result |
|---|---|
| Every image has exactly one allowed class (one of the 7 folder names) | ✅ 209 / 209 |
| Every image is inside its class folder | ✅ 209 / 209 |
| No empty class folder | ✅ all 7 classes populated |
| Total labeled images ≥ 200 | ✅ **209** |
| No exact duplicate files (SHA-256) | ✅ 209 distinct hashes |
| No file appears in two classes | ✅ |
| Manifest paths resolve on disk | ✅ 209 / 209 |
| Manifest counts and byte sums match the disk | ✅ 397.7 MB both |
| `image_id`s unique and consistent across labels and manifest | ✅ P001–P209 |

### 5.4 Cropped copies (4 files flagged in the manifest)

Four images in `labeled_test_set/` are **cropped copies** — recognizable by the `(1)` suffix and by a non-4000 × 1848 resolution. They carry the same capture time as one another and are flagged `cropped_copy = yes` in `data/test_manifest.csv`:

| `image_id` | Class folder | File | Dimensions | Capture time |
|---|---|---|---|---:|
| P197 | `sneaker` | `20261216_212925(1).jpg` | 1848 × 3185 | 21:29:25 |
| P199 | `boot` | `20261216_213113(1).jpg` | 1848 × 2049 | 21:31:13 |
| P200 | `clog` | `20261216_213309(1).jpg` | 1393 × 3981 | 21:33:09 |
| P201 | `clog` | `20261216_213311(1).jpg` | 1593 × 3962 | 21:33:11 |

The corresponding originals (4000 × 1848) are **not** part of the test set. Near-duplicates caused by burst shots or repeated views of the same physical shoe were reviewed manually on 2026-12-20 (file hashes alone cannot find them); nothing was removed — the photos that show the same shoe from another angle stay in the test set (e.g. P015 / P016, §4.3). The planning target was ~30 images per class; class balance is uneven (sandal 10, boot 64) but the hard requirement is met.

### 5.5 Generated files

- `data/test_labels.csv` — one row per image: `image_id,filename,class_name,status,notes` (status `confirmed` for all 209).
- `data/test_manifest.csv` — one row per image: `image_id,filename,class_name,relative_path,width,height,file_size_bytes,sha256,exif_present,cropped_copy`. `relative_path` is relative to the repository root: `labeled_test_set/<class>/<filename>`.
- `image_id` runs `P001`–`P209`, ordered by EXIF capture time, then filename.

### 5.6 Test-set review status (Phase 1 — before any training)

- [x] Manual labeling — 209 / 209 confirmed (one class per photo, folder = class).
- [x] Exact duplicate check — 0 duplicates (209 distinct SHA-256 hashes).
- [x] Near-duplicate review (burst shots, repeated views of the same physical shoe) — **done** (2026-12-20); nothing removed.
- [x] Privacy review — **done** (2026-12-20); no GPS metadata present (0 / 209).
- [x] Cropped copies — **4 kept as-is** (decision 2026-12-20; flagged `cropped_copy = yes` in the manifest).
- [x] Freeze — commit `771abfa`; commit hash recorded in `docs/test_set_freeze.md`; tag `test-set-v1`; verified from a fresh clone.
- [x] Private archive of the originals with their original metadata — kept off GitHub.

### 5.7 Independence and freeze policy

- Phone-test images are never used for training, augmentation, validation, hyperparameter tuning, architecture selection, threshold selection or temperature fitting.
- All model, threshold and hyperparameter choices are made on the validation set.
- The frozen phone-test set is evaluated **once, at the end**; final predictions are saved for every reported number.
- After results are produced the test images and labels are not changed (a genuine annotation problem would be documented transparently, not silently fixed).
- **Freeze procedure:** a dedicated commit containing the final test images, labels, manifest and labeling rules → commit hash recorded in `docs/test_set_freeze.md` → tag `test-set-v1` → files verified from a fresh clone.
- **Freeze status: FROZEN as `test-set-v1`** (commit `771abfa36d5e4b21cbaf30a7a6104a93e5d9d778`). See `docs/test_set_freeze.md`.

## 6. Public training data

Two public Kaggle sources were audited (2026-12-20) and combined. Full audit: [`docs/data_sources.md`](docs/data_sources.md). Raw datasets are kept **out** of this repository.

1. **Shoes Classification Dataset — 13K images** (CC0 Public Domain) — <https://www.kaggle.com/datasets/utkarshsaxenadn/shoes-classification-dataset-13k-images> — 13,715 images, 5 classes: Ballet Flat → `ballet_flat`, Boat → `boat_shoe`, Brogue → `brogue`, Clog → `clog`, Sneaker → `sneaker`.
2. **Shoe vs Sandal vs Boot Dataset — 15K images** (Data files © Original Authors) — <https://www.kaggle.com/datasets/hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images> — 15,000 images, 3 classes: Sandal → `sandal`, Boot → `boot`; **`Shoe` (5,000 images) is dropped** — a generic label is never mapped to a specific class.

**Pipeline and results** (full step-by-step record: [`docs/data_pipeline.md`](docs/data_pipeline.md); scripts in [`scripts/`](scripts/README.md)):

| Step | Script | Result |
|---|---|---|
| 1 Audit | `scripts/01_audit_public_data.py` | 28,715 images found, **0 broken**; 1,354 exact-duplicate groups (SHA-256, within sources only; **0** across sources; **523** groups span `src1`'s own Train/Valid/Test folders → source splits ignored); 5 duplicate groups with conflicting labels |
| 2 Review pack | `scripts/02_export_review_pack.py` | zip of all class images for a local review |
| 3 Manual review | `scripts/03_build_overrides_from_deletions.ps1` | **559 `exclude` rows** in `data/label_overrides.csv` (ballet_flat 45, boat_shoe 244, brogue 182, clog 88) — a visible list; no source image is modified |
| 4 Split | `scripts/04_build_trainval_split.py` | map → overrides → exact dedup → drop conflicts → stratified 80/20 (seed **5113**) |

| Project class | Raw | Excluded | Final | Train | Val |
|---|---:|---:|---:|---:|---:|
| `ballet_flat` | 2,597 | 45 | 2,390 | 1,912 | 478 |
| `boat_shoe` | 2,736 | 244 | 2,165 | 1,732 | 433 |
| `boot` | 5,000 | 0 | 4,998 | 3,998 | 1,000 |
| `brogue` | 2,692 | 182 | 1,905 | 1,524 | 381 |
| `clog` | 2,924 | 88 | 2,470 | 1,976 | 494 |
| `sandal` | 5,000 | 0 | 5,000 | 4,000 | 1,000 |
| `sneaker` | 2,766 | 0 | 2,590 | 2,072 | 518 |
| **Total** | **23,715** | **559** | **21,518** | **17,214** | **4,304** |

Some label noise remains in the web-scraped data (e.g. a few sandals/heels in Ballet Flat) — documented in `docs/data_cleaning.md`, not silently relabelled. Final split files: `data/train.csv`, `data/val.csv`, `data/split_summary.json`, `data/cleaning_report.csv`.

## 7. Splits and leakage prevention

**Final split — `data/train.csv` (17,214) / `data/val.csv` (4,304), seed 5113, stratified 80/20 per class** (`data/split_summary.json`). The same split is used for every comparable experiment.

Checks run on the two CSV files (all pass):

| Check | Result |
|---|---|
| rows | 17,214 + 4,304 = 21,518; 21,518 unique `rel` |
| duplicate SHA-256 inside the split | **0** |
| SHA-256 overlap train ↔ val | **0** |
| excluded `rel` (559) appearing in the split | **0** |
| classes present in both splits | 7 / 7 |
| `labeled_test_set` paths in either file | 0 |
| validation share | 20.00 % |

- **Exact duplicates** collapsed by SHA-256 across the whole pool before splitting (1,627 copies dropped after overrides). **Near-duplicate (perceptual) grouping was not done** — a limitation.
- `src1`'s own Train/Valid/Test split is **ignored** (523 duplicate groups span those folders → leakage if used); `src1` and `src2` have **no** shared duplicate.
- No phone-test image ever enters the public training set. **Train, validation and phone test stay strictly separate.**
- Class counts are reported before/after cleaning and after splitting (`docs/data_cleaning.md` §2); imbalance remedies (class-weighted loss, weighted sampling) are tested as separate validation-selected experiments, one factor at a time.
- **Size-limited runs (decision D33):** the reported runs use a stratified per-class subset of the same split files — ≥ 1,000 train images per class, ~10,000 images total (train + val). A smaller ~5,000-image subset is used first to test/calibrate the code. The flags are in §14.2; the split files are not modified.

## 8. Preprocessing

Implemented in `src/preprocessing.py`, settings in `configs/dataset.yaml` (details: `docs/training_pipeline.md`).

- Inference is **deterministic** and identical for validation, phone test and demo: open image → apply EXIF orientation → RGB → aspect-ratio-preserving letterbox to 224 × 224 (scale `min(224/w, 224/h)`, bilinear resize, centred on a black canvas, **no centre crop**) → float tensor → normalise with ImageNet mean/std for both models.
- Training images only (`moderate_v1`): random resized crop (scale 0.8–1.0, ratio 0.9–1.1), horizontal flip (p=0.5), rotation (±10°), colour jitter (brightness 0.2, contrast 0.2, saturation 0.2, hue 0.02).
- Validation and test: **no augmentation**.
- All settings are stored in `configs/` and recorded with every experiment.

## 9. Models

Implemented in `src/models.py`; settings in `configs/scratch_cnn.yaml`, `configs/resnet18.yaml`.

### 9.1 Model A — compact CNN trained from scratch (PyTorch)

| Stage | Implemented design |
|---|---|
| Input | 3 × 224 × 224 |
| Convolution block 1 | 3×3 conv, 32 channels + BatchNorm + ReLU + MaxPool2×2 |
| Convolution block 2 | 3×3 conv, 64 channels + BatchNorm + ReLU + MaxPool2×2 |
| Convolution block 3 | 3×3 conv, 128 channels + BatchNorm + ReLU + MaxPool2×2 |
| Convolution block 4 | 3×3 conv, 256 channels + BatchNorm + ReLU + MaxPool2×2 |
| Feature aggregation | Global average pooling |
| Regularization | Dropout 0.4 |
| Output | Linear layer, 7 logits |

390,695 parameters; ReLU; **all weights trained from random initialization**; the architecture is fixed between seeds.

### 9.2 Model B — fine-tuned ResNet-18

1. Load ResNet-18 with torchvision `ResNet18_Weights.IMAGENET1K_V1` (`https://download.pytorch.org/models/resnet18-f37072fd.pth`).
2. Replace the final fully connected layer with a 7-output classification layer.
3. Stage 1 (*frozen*): backbone frozen, train the new head — 5 epochs, AdamW lr 0.001.
4. Stage 2 (*finetune*): backbone unfrozen, all layers, smaller learning rate — 20 epochs, AdamW lr 0.0001.
5. Best checkpoint = highest validation macro-F1 across both stages.

11,180,103 parameters; the torchvision version and weight enum are recorded in every run's `env.json` / `config.json`.

### 9.3 Loss and training settings

| Setting | Scratch CNN | ResNet-18 |
|---|---|---|
| Input | 224 × 224 | 224 × 224 |
| Batch size | 32 | 32 |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.001 | 0.001 (frozen head), 0.0001 (finetune) |
| Weight decay | 0.0001 | 0.0001 |
| Maximum epochs | 30 | 5 + 20 |
| Loss | cross-entropy (unweighted) | cross-entropy (unweighted) |
| Early stopping | val macro-F1, patience 7, min_delta 0.0005 | same |

These are starting values; class-weighted cross-entropy or weighted sampling are separate validation experiments if imbalance justifies them.

## 10. Experiments, seeds and metrics

### 10.1 Main experiment matrix

| Experiment | Model | Seed | Purpose |
|---|---|---:|---|
| E01–E03 | Scratch CNN | 42, 123, 2026 | Baseline and seed variation |
| E04–E06 | ResNet-18 | 42, 123, 2026 | Pretrained model and seed variation |

Seeds are set and recorded for Python, NumPy, PyTorch and CUDA. Each run saves: configuration, seed, training/validation history, best epoch, best checkpoint, runtime, GPU/environment info, validation predictions, validation metrics, status and notes — including failed runs.

### 10.2 Metrics and statistics

- **Main metric:** macro-F1 (each class weighted equally). **Additional:** accuracy, macro precision/recall, per-class precision/recall/F1, confusion matrix, class support.
- **Domain drop:** `macro-F1(validation) − macro-F1(phone test)`, with a 95 % CI from **independent** resampling of the validation and phone-test sets in each bootstrap iteration (5 000 iterations, 2.5th / 97.5th percentiles).
- **Main comparison (ResNet-18 vs. scratch CNN on the same phone photos):** **paired** bootstrap over the same sampled image indices for both models (5 000 iterations), 95 % CI from percentiles. Mean and spread over the three seeds are reported separately from the bootstrap CI.
- **Calibration:** reliability diagram with a documented binning rule (initially 15 bins), ECE before and after temperature scaling; temperature fitted on validation data only.
- **Selective prediction:** accept if max softmax probability ≥ τ, else abstain; coverage vs. selective accuracy curve; τ chosen on validation data only; report coverage, selective accuracy, accepted and abstained counts on the phone test.

## 11. Results

> Runs E01–E06 on the ~10,000-image subset (7,000 train / 2,961 val), phone test = frozen 209 photos. Values from `results/summary.csv` / `results/tables.md` (recomputed from saved predictions — see `predictions/`); per-run numbers are in `experiments/experiment_log.csv`, `experiments/E0x/metrics_val.json` and `results/E0x/summary.json`. Figures: `reports/figures/` (`<exp>_training_curves.png`, `<exp>_confusion_phone.png`, `<exp>_reliability_phone_{before,after}.png`, `<exp>_coverage_phone.png`, `class_distribution.png`).

### 11.1 Main model comparison

| Model | Seed | Validation macro-F1 | Phone-test macro-F1 | Domain drop |
|---|---:|---:|---:|---:|
| Scratch CNN | 42 | 0.6905 | 0.0611 | +0.6294 |
| Scratch CNN | 123 | 0.6966 | 0.0775 | +0.6192 |
| Scratch CNN | 2026 | 0.6130 | 0.0873 | +0.5257 |
| ResNet-18 | 42 | 0.9179 | 0.3061 | +0.6118 |
| ResNet-18 | 123 | 0.9105 | 0.2893 | +0.6212 |
| ResNet-18 | 2026 | 0.9070 | 0.2942 | +0.6129 |

Mean ± SD over the three seeds: Scratch CNN validation 0.6667 ± 0.0466, phone 0.0753 ± 0.0132, domain drop +0.5914 ± 0.0572; ResNet-18 validation 0.9118 ± 0.0056, phone 0.2965 ± 0.0086, domain drop +0.6153 ± 0.0051.

| Comparison | Point | 95 % CI |
|---|---:|---|
| Paired bootstrap, phone macro-F1: ResNet-18 − scratch CNN, seed 42 (E04 − E01) | +0.2450 | [0.1840, 0.3009] |
| … seed 123 (E05 − E02) | +0.2118 | [0.1575, 0.2642] |
| … seed 2026 (E06 − E03) | +0.2069 | [0.1462, 0.2628] |

Domain-drop 95 % CI (independent resampling, 5,000 iterations): E01 [0.5956, 0.6620]; E02 [0.5846, 0.6535]; E03 [0.4901, 0.5611]; E04 [0.5587, 0.6727]; E05 [0.5732, 0.6747]; E06 [0.5601, 0.6732].

### 11.2 Calibration

Per-run values (ECE, 15 bins; temperature fitted on validation only):

| Experiment | Model | Seed | Temperature | Validation ECE before → after | Phone ECE before → after |
|---|---|---:|---:|---:|---:|
| E01 | Scratch CNN | 42 | 0.9547 | 0.0404 → 0.0273 | 0.3162 → 0.3252 |
| E02 | Scratch CNN | 123 | 0.9702 | 0.0333 → 0.0316 | 0.2844 → 0.2902 |
| E03 | Scratch CNN | 2026 | 1.0620 | 0.0177 → 0.0238 | 0.2445 → 0.2309 |
| E04 | ResNet-18 | 42 | 1.9121 | 0.0437 → 0.0072 | 0.5084 → 0.3798 |
| E05 | ResNet-18 | 123 | 1.7747 | 0.0422 → 0.0119 | 0.4616 → 0.3282 |
| E06 | ResNet-18 | 2026 | 1.2548 | 0.0212 → 0.0193 | 0.4520 → 0.3999 |

Mean ± SD over seeds: Scratch CNN temperature 0.9956 ± 0.0580, phone ECE 0.2817 ± 0.0359 → 0.2821 ± 0.0477; ResNet-18 temperature 1.6472 ± 0.3467, phone ECE 0.4740 ± 0.0302 → 0.3693 ± 0.0370, validation ECE 0.0128 ± 0.0061 after scaling.

### 11.3 Selective prediction

Threshold τ selected on validation only (temperature-scaled probabilities); applied unchanged to the phone test (209 images):

| Experiment | Model | Seed | τ | Phone coverage | Phone selective accuracy | Accepted | Abstained |
|---|---|---:|---:|---:|---:|---:|---:|
| E01 | Scratch CNN | 42 | 0.8215 | 0.0048 | 0.0000 | 1 | 208 |
| E02 | Scratch CNN | 123 | 0.8024 | 0.0000 | 0.0000 | 0 | 209 |
| E03 | Scratch CNN | 2026 | 0.8274 | 0.0000 | 0.0000 | 0 | 209 |
| E04 | ResNet-18 | 42 | 0.6050 | 0.6842 | 0.4266 | 143 | 66 |
| E05 | ResNet-18 | 123 | 0.5810 | 0.6555 | 0.4453 | 137 | 72 |
| E06 | ResNet-18 | 2026 | 0.6526 | 0.6459 | 0.3778 | 135 | 74 |

Mean ± SD over seeds: Scratch CNN phone coverage 0.0016 ± 0.0028; ResNet-18 phone coverage 0.6619 ± 0.0199, selective accuracy 0.4165 ± 0.0348.

### 11.4 Observations

- Large domain drop for both models: ResNet-18 validation macro-F1 0.91 → phone 0.30; Scratch CNN 0.67 → 0.08. The paired bootstrap difference on the phone test (ResNet-18 − scratch CNN) is positive in all seeds (≈ +0.21 to +0.25; CIs exclude 0).
- On the phone test the models never predict `boot` (64 photos) or `sandal` (10 photos): per-class phone F1 = 0 for both classes in every run (ResNet-18, seed 42: `boot` mostly predicted as `sneaker` (34) or `clog` (18), `sandal` mostly as `sneaker` (8)). `brogue` is the strongest phone class (F1 0.61–0.65 ResNet).
- Calibration: temperature scaling improves validation ECE strongly for ResNet-18 and reduces phone ECE (0.47 → 0.37 mean) but phone ECE remains high (confidence still overestimated on the phone domain).
- Selective prediction: for the scratch CNN the validation-selected threshold is so high that almost nothing is accepted on the phone test (coverage ≈ 0); for ResNet-18, ~66 % coverage with ~42 % selective accuracy — higher than overall phone accuracy (≈ 35 %), but absolute numbers stay low.
- Training: ResNet-18 early-stopped in all seeds (best epochs 17 / 13 / 8); scratch CNN best epochs 27 / 27 / 12, seed 2026 stopped early at epoch 19.

### 11.4b Negative results

Results that did not work as hoped, with the reason (required by the brief; also in the report):

1. **Temperature scaling does not fix the phone-domain calibration of the scratch CNN.** Its fitted temperature is ≈ 1 (mean 0.996 ± 0.058 — the fit is essentially the identity), and its phone ECE stays at ≈ 0.28 (mean 0.2817 → 0.2821; it rises slightly in 2 of 3 seeds). The validation-fitted temperature cannot repair the domain shift: on validation the scratch CNN is already nearly calibrated, so one global temperature has almost nothing to correct, while on phone photos its confidence is far too high.
2. **Selective prediction is useless for the scratch CNN on the phone test.** Because its validation accuracy is only ≈ 0.67, the rule "validation selective accuracy ≥ 0.95" forces τ ≈ 0.80–0.83; on phone photos its confidence is even lower, so coverage is ≈ 0 (0–1 of 209 photos accepted). The model abstains on almost everything — honest, but no practical use.
3. **ResNet-18 phone accuracy stays low even when it accepts.** ~66 % coverage with ~42 % selective accuracy — better than the ≈ 35 % overall accuracy, but not usable. Temperature scaling lowers its phone ECE from 0.47 to 0.37, still far from calibrated (validation ECE after scaling 0.013).
4. **Scratch CNN seed 2026 (E03) is a much weaker training run**: macro-F1 0.613 vs 0.690 / 0.697 for the other two seeds — early stopping at epoch 19 (validation macro-F1 did not improve for 7 epochs after the best epoch 12). A reminder that a small from-scratch CNN is seed-sensitive (SD 0.047 vs 0.006 for ResNet-18).
5. **`boot` and `sandal` are learned on validation (F1 0.96–1.00) and never predicted on phone photos** (phone F1 = 0 in all six runs) — the training data for these classes is one source of tiny thumbnails only. Experiment 2 (§11.5) is the test of this explanation.
6. **Training bug found (T01):** the first GPU run failed with a tensor-device mismatch (`Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same`) because the model was not moved to the device; fixed (commit `5c88f9b`), the failed row is kept in the experiment log.
7. **Not done because they were judged low value:** upscaling the 136 × 102 `src2` images and synthetic background replacement on `src2` (decision D41) — resizing adds no new detail and repainting the background keeps the low-detail object. Recorded as a rejected alternative.

### 11.5 Experiment 2 — second source for `boot` and `sandal` (done)

Experiment 1 (E01–E06, §11.1–11.4) and its files stay unchanged. Experiment 2 is a separate change made after the experiment-1 phone-test evaluation: one factor at a time, everything else as in experiment 1.

**Reason.** In experiment 1 `boot` and `sandal` existed only in `src2` (136 × 102 px thumbnails) and were never predicted on the phone photos (phone F1 = 0 in every run, §11.4), although validation F1 was 0.91–1.00.

**Change — new data source `src3_noobyogi_shoe`.**

- Dataset: `noobyogi0100/shoe-dataset` (CC0) — <https://www.kaggle.com/datasets/noobyogi0100/shoe-dataset>. Only two of its six classes are used: `boots` → `boot`, `sandals` → `sandal`. `flip_flops`, `loafers`, `sneakers` and `soccer_shoes` are ignored.
- Cleaning of the new images: PIL verify, SHA-256; exact duplicates (inside the new source and against the v1 hashes) dropped, same-bytes groups dropped, phone-test hashes excluded (delete-only).
- **Balanced old + new mix for `boot` and `sandal`:** new images split 80/20 train/val (seed 5113); old `src2` rows of the same class sampled to the same count (seed 5113) → old:new = 1:1 in train and in val. Up to 1,000 `src2` rows per class were available, so the 1:1 ratio is reached.
- The other 5 classes are copied unchanged from `data/train.csv` / `data/val.csv`. Those v1 files are not modified.
- v2 files (new): `data/new_source.csv` (kept new rows with width/height), `data/train_v2.csv`, `data/val_v2.csv` (same columns as v1), `data/split_summary_v2.json`, `data/cleaning_report_v2.csv`. Generated by `scripts/05_add_new_source.py` on Kaggle (all three datasets attached): 598 new images found, 586 kept (293 boot + 293 sandal; 12 exact duplicates inside the new source dropped), **v2 = 10,152 train / 2,540 val = 12,692** (boot and sandal 468 / 118 each; the other 5 classes as in v1).
- `configs/dataset_v2.yaml` — identical to `configs/dataset.yaml` except `train_csv`/`val_csv` (v2 files), `split_version: split-v2-seed5113`, `dataset_version: public-v2-new-boot-sandal`.

**Runs.** Both models, same three seeds, same configs as experiment 1 (`configs/scratch_cnn.yaml`, `configs/resnet18.yaml`), no size-limit flags (the v2 lists already hold 1,000 train / 430 val rows per class for the 5 unchanged classes and about 480 / 120 per mixed class):

| Experiment | Model | Seed | Dataset config |
|---|---|---:|---|
| E07 | Scratch CNN | 42 | `configs/dataset_v2.yaml` |
| E08 | Scratch CNN | 123 | `configs/dataset_v2.yaml` |
| E09 | Scratch CNN | 2026 | `configs/dataset_v2.yaml` |
| E10 | ResNet-18 | 42 | `configs/dataset_v2.yaml` |
| E11 | ResNet-18 | 123 | `configs/dataset_v2.yaml` |
| E12 | ResNet-18 | 2026 | `configs/dataset_v2.yaml` |

`src.train` records the dataset config path in `experiments/<id>/config.json`; `src.evaluate` reads it from there, so validation metrics, temperature scaling and the selective threshold of E07–E12 use `data/val_v2.csv`.

**Reporting rules.** Experiment-2 phone-test numbers are **exploratory**: the phone test has already been evaluated once for experiment 1, so it is no longer a strictly unseen test. The experiment-1 numbers stay the main reported results; experiment 2 is reported separately.

**Results** (Kaggle Tesla T4, 2026-12-20, notebook `notebooks/03_experiment2_new_source.ipynb`; artifacts `experiments/E07…E12`, `results/E07…E12`, `predictions/*/E07…E12`, `reports/figures/E07_*…E12_*`; log rows in `experiments/experiment_log.csv`):

| Experiment | Model | Seed | Validation macro-F1 | Phone-test macro-F1 | Domain drop |
|---|---|---:|---:|---:|---:|
| E07 | Scratch CNN | 42 | 0.5708 | 0.0929 | +0.4779 |
| E08 | Scratch CNN | 123 | 0.5478 | 0.0938 | +0.4540 |
| E09 | Scratch CNN | 2026 | 0.6006 | 0.1185 | +0.4821 |
| E10 | ResNet-18 | 42 | 0.9124 | 0.4276 | +0.4848 |
| E11 | ResNet-18 | 123 | 0.9073 | 0.4301 | +0.4772 |
| E12 | ResNet-18 | 2026 | 0.9063 | 0.3237 | +0.5826 |

Mean ± SD over the three seeds: Scratch CNN validation 0.5731 ± 0.0265, phone 0.1017 ± 0.0145, drop +0.4713 ± 0.0152; ResNet-18 validation 0.9087 ± 0.0033, phone 0.3938 ± 0.0607, drop +0.5149 ± 0.0588.

| Comparison (same seed, phone test) | Difference ResNet-18 − scratch CNN | 95 % paired-bootstrap CI |
|---|---:|---|
| seed 42 (E10 − E07) | +0.3347 | [0.2610, 0.4028] |
| seed 123 (E11 − E08) | +0.3362 | [0.2549, 0.4105] |
| seed 2026 (E12 − E09) | +0.2052 | [0.1297, 0.2818] |

Domain-drop 95 % CI (independent resampling, 5,000 iterations, same procedure as experiment 1): E07 [0.4362, 0.5182]; E08 [0.4144, 0.4935]; E09 [0.4372, 0.5263]; E10 [0.4233, 0.5529]; E11 [0.4097, 0.5537]; E12 [0.5169, 0.6584]. Re-computed from `predictions_T1.csv` with `src.utils` (same numbers as `results/E0x/summary.json`).

| Experiment | Model | Seed | T | Val ECE before→after | Phone ECE before→after | τ | Phone coverage | Phone selective accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E07 | Scratch CNN | 42 | 1.0918 | 0.0369 → 0.0546 | 0.2376 → 0.2239 | 0.9351 | 0.0000 | 0.0000 |
| E08 | Scratch CNN | 123 | 1.0577 | 0.0441 → 0.0589 | 0.2103 → 0.2033 | 0.9285 | 0.0000 | 0.0000 |
| E09 | Scratch CNN | 2026 | 1.0608 | 0.0212 → 0.0305 | 0.2269 → 0.2209 | 0.8942 | 0.0000 | 0.0000 |
| E10 | ResNet-18 | 42 | 1.9206 | 0.0509 → 0.0163 | 0.3506 → 0.1926 | 0.6803 | 0.4163 | 0.6322 |
| E11 | ResNet-18 | 123 | 2.0061 | 0.0571 → 0.0237 | 0.3491 → 0.1799 | 0.6961 | 0.4115 | 0.5698 |
| E12 | ResNet-18 | 2026 | 1.8760 | 0.0537 → 0.0186 | 0.4270 → 0.3022 | 0.6500 | 0.6220 | 0.5538 |

Mean ± SD: Scratch CNN T 1.0701 ± 0.0189, phone ECE 0.2250 ± 0.0138 → 0.2160 ± 0.0111, phone coverage 0; ResNet-18 T 1.9342 ± 0.0661, phone ECE 0.3756 ± 0.0445 → 0.2249 ± 0.0672, phone coverage 0.4833 ± 0.1202, phone selective accuracy 0.5853 ± 0.0414.

**Phone per-class F1, mean ± SD over seeds** (experiment 2):

| Class | Scratch CNN (E07–E09) | ResNet-18 (E10–E12) | experiment 1 ResNet-18 (E04–E06), per-seed range |
|---|---:|---:|---|
| `ballet_flat` | 0.19 ± 0.02 | 0.31 ± 0.15 | 0.21–0.26 |
| `boat_shoe` | 0.07 ± 0.03 | 0.40 ± 0.10 | 0.29–0.43 |
| `boot` | 0.00 | **0.58 ± 0.06** | 0.00 |
| `brogue` | 0.06 ± 0.11 | 0.52 ± 0.14 | 0.61–0.65 |
| `clog` | 0.11 ± 0.04 | 0.45 ± 0.09 | 0.42–0.47 |
| `sandal` | 0.00 | **0.13 ± 0.06** | 0.00 |
| `sneaker` | 0.28 ± 0.01 | 0.36 ± 0.09 | 0.37–0.42 |

**Observations**

- **`boot` becomes learnable on phone photos for ResNet-18:** phone F1 0.00 → 0.53 / 0.55 / 0.64 (recall 0.45 / 0.59 / 0.88; 29 / 38 / 56 of the 64 phone boots found). The model now predicts `boot` on phone photos (46 / 73 / 110 predictions in E10 / E11 / E12), where experiment 1 predicted it on none. The other five classes change little or not at all (the training rows are the same).
- **`sandal` only improves partly**: phone F1 0.00 → 0.07 / 0.19 / 0.13 (1 / 3 / 4 of the 10 phone sandals correct). There are only 10 sandal phone photos (macro-F1 gives this class the same weight as boot), and only 293 sandal images in the new source. The sandal recall per seed is 0.10 / 0.30 / 0.40 with precision 0.05 / 0.14 / 0.08 (many non-sandals are now predicted as `sandal`).
- **Validation is no easier than before for `boot` / `sandal`** (validation F1 0.92–0.96): validation for these classes is now half `src3` photos and half `src2` thumbnails (59 + 59 per class). The gain appears on the phone photos, not on validation — the validation metric of experiment 2 is a different, harder validation set than experiment 1's (2540 vs 2961 rows; overall ResNet val 0.9087 vs 0.9118, scratch 0.5731 vs 0.6667 — the drop for the scratch CNN is because the validation `src2` part was reduced from 430 to 59 rows).
- **Scratch CNN does not benefit:** phone macro-F1 0.10 vs 0.08 in experiment 1; it still never predicts `boot` or `sandal` on any phone photo. All 6 runs with the new data: scratch phone F1 0.09–0.12 (vs 0.06–0.09 in experiment 1).
- **ResNet-18 phone macro-F1 0.394 ± 0.061 vs 0.297 ± 0.009 in experiment 1** (exploratory comparison; test set already seen). Seed 2026 is lower than the other two (0.324), its binomial variance is driven by the boot precision/recall trade-off (recall 0.88, precision 0.51).
- **Calibration:** phone ECE after temperature scaling drops to 0.22 mean for ResNet-18 (0.37 in experiment 1) — a side effect of more classes being right, not a separate change. For the scratch CNN the temperature is again ≈ 1 (1.07), the validation ECE after scaling is slightly worse than before (0.048 vs 0.034 — the fitted temperature softens an already-calibrated validation set), and the phone ECE stays ≈ 0.22.
- **Selective prediction:** with the new data, ResNet-18's validation-selected τ (0.65–0.70) gives 41–62 % phone coverage and 57–63 % selective accuracy (higher than its ≈ 45 % phone accuracy). The scratch CNN still accepts nothing on phone photos (τ 0.89–0.94, validation coverage ≤ 0.11).
- Training: ResNet-18 ran 25 / 25 / 23 epochs (best 18 / 23 / 16; early stopping in all seeds), scratch CNN ran 21 / 19 / 29 epochs (best 14 / 12 / 22; early stopping in all seeds — 30 epochs is rarely reached).
- **The experiment-1 conclusion stands:** the main result (E01–E06) is still the first, non-exploratory evaluation of the frozen phone test. Experiment 2 is a follow-up that was decided after that evaluation; it shows that the `boot` / `sandal` failure was chiefly a training-data problem, and that even with more data ResNet-18 reaches only ≈ 0.39 phone macro-F1 with ≈ 0.51 domain drop.

Status: data (§11.5 above), runs E07–E12 and evaluation done; experiment-2 artifacts committed (no weights).

### 11.6 Failure analysis (experiment 1, phone test)

> Note: this section and `failure_gallery.png` describe experiment 1. Experiment 2 (§11.5) later added a new source for `boot` and `sandal`: on the E10–E12 ResNet-18 models phone F1 is 0.58 ± 0.06 for `boot` and 0.13 ± 0.06 for `sandal`, so the `src2_only_class` group below shows the experiment-1 state, not the final state of the project.

Built from the saved phone-test predictions of the best experiment-1 run (ResNet-18, seed 42, E04: 209 photos, 135 errors) — no model was re-run. Script: `src/failure_gallery.py` (`python -m src.failure_gallery --experiment E04`); outputs: `reports/failure_gallery.csv` (one row per error: image ID, true class, predicted class, confidence, accepted / abstained, cause, note) and `reports/figures/failure_gallery.png` (contact sheet, six examples per cause group). The per-image cause and note are in `reports/failure_gallery_notes.csv` (assigned by looking at the photos); the script assigns the groups `boot` / `sandal` → `src2_only_class` first, then the visual cause from the notes file, with a rule-based fallback (confusable class pair → `look_alike`, else `other`).

All 135 phone-test errors of E04 by cause (82 of them were **accepted** by the selective threshold τ = 0.605, 53 abstained):

| Cause group | Errors | Share | Accepted among errors |
|---|---:|---:|---:|
| `src2_only_class` — true class `boot` (64) or `sandal` (10) | 74 | 55 % | 48 |
| `look_alike` — same shape / colour / trim as the predicted class (e.g. `ballet_flat` → `clog` / `sneaker`, `boat_shoe` → `clog` / `sneaker`, `brogue` → `boat_shoe` / `sneaker`) | 50 | 37 % | 31 |
| `cluttered_scene` — rack or several shoes in the frame | 5 | 4 % | 2 |
| `camera_angle_partial` — unusual angle or partly out of view | 2 | 1 % | 0 |
| `small_in_frame` — shoe small in the frame | 1 | 1 % | 0 |
| `other` — no single clear cause (incl. novelty slippers P093, a shoe held in hand P025, a flat worn in a crowd P102) | 3 | 2 % | 1 |

Observations:

- The largest group is the two classes that experiment 1 could only learn from the tiny `src2` thumbnails (`boot`, `sandal`): **every** phone photo of these two classes is an error (74 / 74), and 48 of them are accepted with confidence ≥ 0.605 (median 0.77) - the model is confidently wrong. This is the failure that experiment 2 targets (§11.5). After experiment 2 `boot` is partly learned on phone photos (ResNet-18 phone F1 0.58 ± 0.06 for `boot`, 0.13 ± 0.06 for `sandal`; §11.5), so this failure is reduced but not removed.
- The second group is class confusion between look-alike classes; again most are accepted with high confidence (e.g. P176 `boat_shoe` → `sneaker`, conf 0.99; P105 `ballet_flat` → `sneaker`, conf 0.97).
- The remaining visual causes are rare in this run: 5 errors in cluttered scenes, 2 partial / unusual-angle views, 1 small-in-frame shot, 3 without a single clear cause. No error is attributed to lighting or blur alone.
- The gallery figure shows up to six errors per group, taken from the saved predictions; within each group the highest-confidence errors come first (sorted by confidence, not hand-picked).

The scratch CNN runs (E01–E03) have 191 / 186 / 182 phone-test errors (macro-F1 0.06–0.09); the 74 `boot` / `sandal` photos are all errors in all three runs, and no run predicts `boot` or `sandal` on any photo (0 predictions).

## 12. Repository layout

```text
shoe_classification_project/
├── README.md                 ← this file
├── .gitignore                ← excludes credentials, private originals, raw data, weights, caches
├── labeled_test_set/         # the own phone-photo test set, one subfolder per class (frozen, 209 images)
│   ├── ballet_flat/
│   ├── boat_shoe/
│   ├── boot/
│   ├── brogue/
│   ├── clog/
│   ├── sandal/
│   └── sneaker/
├── data/
│   ├── test_labels.csv       # image_id,filename,class_name,status,notes            (209 rows)
│   ├── test_manifest.csv     # image_id,filename,class_name,relative_path,width,height,file_size_bytes,sha256,exif_present,cropped_copy (209 rows)
│   ├── label_overrides.csv   # 559 manual `exclude` rows for the training images
│   ├── train.csv             # rel,source,source_class,project_class,sha256          (17,214 rows)
│   ├── val.csv               # same columns                                         (4,304 rows)
│   ├── split_summary.json    # seed 5113, counts, rules
│   ├── cleaning_report.csv   # per class×source: before, after_dedup, train, val, dropped_dup
│   ├── new_source.csv        # exp. 2 new source rows: rel,source,source_class,project_class,sha256,width,height (586 rows)
│   ├── train_v2.csv          # exp. 2 split: rel,source,source_class,project_class,sha256 (10,152 rows)
│   ├── val_v2.csv            # same columns (2,540 rows)
│   ├── split_summary_v2.json # seed 5113, counts, rules (exp. 2)
│   └── cleaning_report_v2.csv # exp. 2 per class×source: v1, new available, new train/val, v2 train/val
├── docs/
│   ├── data_pipeline.md      # step-by-step record of the public-data work (run order)
│   ├── training_pipeline.md  # training / evaluation / comparison code and settings
│   ├── data_sources.md       # datasets, licences, audit, citations
│   ├── data_cleaning.md      # cleaning rules, duplicates, label noise, override workflow
│   ├── decisions.md          # dated decision log D01–D41
│   ├── labeling_guidelines.md
│   └── test_set_freeze.md
├── scripts/                  # the data pipeline scripts in run order (see scripts/README.md)
│   ├── 01_audit_public_data.py
│   ├── 02_export_review_pack.py
│   ├── 03_build_overrides_from_deletions.ps1 / .py
│   ├── 04_build_trainval_split.py
│   ├── 05_add_new_source.py  # experiment 2: v2 split with the new boot/sandal source
│   └── deprecated_review_label_noise_sheets.py
├── requirements.txt          # pinned dependencies (versions recorded by the first Kaggle GPU run)
├── configs/                  # dataset.yaml, dataset_v2.yaml (exp. 2), scratch_cnn.yaml, resnet18.yaml
├── src/                      # preprocessing, dataset, models, inference, utils, calibration,
│                             # selective_prediction, train, evaluate, compare, plots, failure_gallery
├── experiments/              # experiment_log.csv, notes.md, <experiment_id>/ (runs; checkpoints not committed)
├── predictions/              # validation/<id>/predictions.csv, phone_test/<id>/predictions.csv
├── results/                  # <id>/summary.json, summary.csv, tables.md, bootstrap CI tables
├── reports/                  # figures/, failure_gallery.csv, failure_gallery_notes.csv (+ local final_report.pdf, not committed)
├── slides/                   # local defense.pptx / defense.pdf (not committed; submitted via Teams)
├── models/                   # README with weight download links + SHA-256 (weights: GitHub Release weights-v1, not committed)
├── notebooks/                # completed Kaggle notebooks with outputs (see notebooks/README.md)
│   ├── 01_step2_data_preparation.ipynb
│   └── 02_step3_training.ipynb
└── demo.py                   # one-command inference demo
```

`labeled_test_set/` lives at the repository root; the manifest's `relative_path` column is relative to the repository root (`labeled_test_set/<class>/<filename>`).

What belongs in GitHub: source code, configurations, pinned requirements, documentation, experiment log, the author's **privacy-reviewed** test set, test labels and manifest, saved predictions, report and slides, inference demo, and stable links to trained weights (GitHub Releases rather than large weights in Git history).

## 13. Environment and compute

- **Training:** Kaggle GPU (primary), Google Colab GPU (backup). Actual accelerator, Python, PyTorch/torchvision and CUDA versions are recorded per experiment; dependencies are pinned in `requirements.txt`.
- **Local computer:** photo organisation and labelling, repository management, documentation, inference-demo testing, report and slides.

## 14. Commands

### 14.1 Data pipeline (Phase 2 — done; see `docs/data_pipeline.md`)

Run in a Kaggle notebook with both datasets added via **+ Add Input** (paste the script in a cell):

| Order | Script | Output |
|---:|---|---|
| 1 | `scripts/01_audit_public_data.py` | `/kaggle/working/audit/` |
| 2 | `scripts/02_export_review_pack.py` | `/kaggle/working/review_pack/review_pack.zip` |
| 3 | local: `powershell -ExecutionPolicy Bypass -File scripts\03_build_overrides_from_deletions.ps1 -Folder <extracted review_pack> -Out shoe_classification_project\data\label_overrides.csv` | `data/label_overrides.csv` |
| 4 | `scripts/04_build_trainval_split.py` (with `label_overrides.csv` uploaded to the notebook) | `/kaggle/working/split/` → copy to `data/` |

### 14.2 Training (Kaggle GPU; both public datasets added via **+ Add Input**)

```bash
pip install -r requirements.txt
python -m src.train --config configs/scratch_cnn.yaml --experiment-id E01 --seed 42
python -m src.train --config configs/scratch_cnn.yaml --experiment-id E02 --seed 123
python -m src.train --config configs/scratch_cnn.yaml --experiment-id E03 --seed 2026
python -m src.train --config configs/resnet18.yaml    --experiment-id E04 --seed 42
python -m src.train --config configs/resnet18.yaml    --experiment-id E05 --seed 123
python -m src.train --config configs/resnet18.yaml    --experiment-id E06 --seed 2026
```

`--train-root` overrides `/kaggle/input` (image root of the `rel` paths). `--dataset-config configs/dataset_v2.yaml` selects the experiment-2 data (§11.5); without the flag `configs/dataset.yaml` is used.

**Size-limited runs** (stratified subset of the same split files; `data/train.csv` / `data/val.csv` are not modified) — `--max-per-class-train N` and `--max-per-class-val M` keep at most N / M rows of every class (subset seed 5113):

| Stage | Flags | Train | Val | Total | Per class (train + val) |
|---|---|---:|---:|---:|---|
| Code test / calibration | `--max-per-class-train 600 --max-per-class-val 150` | 4,200 | 1,050 | 5,250 | 600 + 150 = 750 |
| Final runs | `--max-per-class-train 1000 --max-per-class-val 430` | 7,000 | 2,961 | 9,961 | 1,000 + 381–430 = 1,381–1,430 |
| Full split (reference) | (no flags) | 17,214 | 4,304 | 21,518 | 1,524–5,000 |

The subset used by a run is recorded in `experiments/<id>/config.json` (`data_limit`), `metrics_val.json` (`num_train`, `num_val`) and the experiment-log `notes`; `src/evaluate` uses the same validation subset as the run it evaluates.

### 14.3 Final evaluation (run once, after all six runs)

```bash
python -m src.evaluate --experiments E01 E02 E03 E04 E05 E06
python -m src.compare
python -m src.plots --experiments E01 E02 E03 E04 E05 E06
```

### 14.3b Experiment 2 - data build and runs (done)

Kaggle notebook (same account), **three datasets added via + Add Input**: the two experiment-1 datasets and `noobyogi0100/shoe-dataset`. Clone the repository fresh into the notebook (`/kaggle/working/shoe_classification_project`).

```bash
# 1. build the v2 split -> /kaggle/working/split_v2/
python scripts/05_add_new_source.py /kaggle/working/shoe_classification_project
# 2. copy split_v2/* into data/ (new_source.csv, train_v2.csv, val_v2.csv,
#    split_summary_v2.json, cleaning_report_v2.csv) and commit them to the repository
# 3. training (no --max-per-class flags; v2 lists already hold the subset sizes)
python -m src.train --config configs/scratch_cnn.yaml --experiment-id E07 --seed 42   --dataset-config configs/dataset_v2.yaml --change "exp2: v2 data, boot/sandal new source src3 (balanced old+new)"
python -m src.train --config configs/scratch_cnn.yaml --experiment-id E08 --seed 123  --dataset-config configs/dataset_v2.yaml --change "exp2: v2 data, boot/sandal new source src3 (balanced old+new)"
python -m src.train --config configs/scratch_cnn.yaml --experiment-id E09 --seed 2026 --dataset-config configs/dataset_v2.yaml --change "exp2: v2 data, boot/sandal new source src3 (balanced old+new)"
python -m src.train --config configs/resnet18.yaml    --experiment-id E10 --seed 42   --dataset-config configs/dataset_v2.yaml --change "exp2: v2 data, boot/sandal new source src3 (balanced old+new)"
python -m src.train --config configs/resnet18.yaml    --experiment-id E11 --seed 123  --dataset-config configs/dataset_v2.yaml --change "exp2: v2 data, boot/sandal new source src3 (balanced old+new)"
python -m src.train --config configs/resnet18.yaml    --experiment-id E12 --seed 2026 --dataset-config configs/dataset_v2.yaml --change "exp2: v2 data, boot/sandal new source src3 (balanced old+new)"
# 4. evaluation (exploratory phone test; dataset config is read from experiments/<id>/config.json)
python -m src.evaluate --experiments E07 E08 E09 E10 E11 E12
python -m src.plots --experiments E07 E08 E09 E10 E11 E12
```

Experiment-2 outputs use the same roots as experiment 1 (`experiments/E07…E12`, `predictions/…/E07…E12`, `results/E07…E12`, `reports/figures/E07_*…`); no experiment-1 file is overwritten. `python -m src.compare` writes `results/summary.csv`, `results/tables.md` and the CI tables for the experiments it is given, so it is not run on `results/` after experiment 2 (experiment-1 tables stay as they are).

### 14.4 Inference demo

```bash
python demo.py --image path/to/shoe.jpg --weights experiments/E04/best.pt
```

Loads the model and class mapping, applies the documented deterministic preprocessing, prints the predicted class and class probabilities, and applies the validation-selected temperature and selective-prediction threshold (`results/<id>/summary.json`) to return either a class prediction or an abstention message. It does not need test labels.

**Demo test (done 2026-12-21, local CPU, torch 2.16.0).** `python demo.py --image labeled_test_set/boot/20261216_210426.jpg --weights E04_best.pt --device cpu` (the E04 checkpoint downloaded from the release; the photo is P113, `boot`):

```text
Model:        resnet18 (experiment E04)
Prediction:   sneaker  (confidence 0.8003)
  sneaker      0.8003
  clog         0.1142
  ballet_flat  0.0578
ABSTENTION CHECK: accepted (confidence 0.8003 >= tau 0.6050)
```

The output equals the saved E04 phone-test prediction for P113 (`predictions/phone_test/E04/predictions.csv`: `sneaker`, confidence 0.800305) — the demo path gives the same numbers as the final evaluation. The prediction is a wrong but confident one (true class `boot`), the typical `boot` error of experiment 1 (§11.6).

## 15. Privacy and data handling

- Own phone photos were reviewed for recognizable faces and personal information before publishing (2026-12-20); no GPS metadata is present in `labeled_test_set/` (0 / 209 files), and no face, document or other identifying content was found to need blurring or removal.
- A private archive of the original phone files and their metadata is kept for provenance and defence preparation; private originals are never pushed to GitHub.
- `.env`, tokens, credentials and personal data are never committed (`.gitignore` covers them).
- Public training datasets are not redistributed unless their licence explicitly permits it; the repository holds download instructions and citations instead.

## 16. Known limitations and risks

- The `labeled_test_set/` has **209 images**, above the required 200, but the class distribution is uneven (`sandal` 10, `boot` 64) — macro-F1 gives each class equal weight, so the small classes carry large variance.
- Four images in `labeled_test_set/` are **cropped copies** (`(1)` suffix, non-standard resolution); they are flagged in `data/test_manifest.csv` (`cropped_copy = yes`) and were kept as-is by decision (2026-12-20).
- The whole phone test set was captured in a single session with one phone model (Samsung Galaxy S23 FE, 2026-12-16 evening); this reflects the intended real-world condition but limits variety.
- Public training data: the datasets are web-scraped and contain **label noise** (e.g. sandals/heels in Ballet Flat). 559 clearly wrong images were excluded by manual review; remaining noise is documented, not relabelled. `src2` (`boot`, `sandal`) has only "Data files © Original Authors" licence → used for training only, raw data not redistributed.
- `src2` images are tiny (136 × 102 px) and visually very different from the `src1` images (~200–400 px, white background) — the training set mixes two source styles (`src2` is the only source of `boot` and `sandal`).
- Duplicate control: only **exact** SHA-256 duplicates were collapsed (plus 5 cross-class conflict groups dropped); **perceptual near-duplicate grouping was not done**. Consequence: repeated listings (same product photographed several times) may put near-identical training images in both train and val, so validation may be slightly optimistic. No grouping was added later because it would change the frozen split; it is a known limitation of the validation numbers.
- The test set may contain repeated views of the same physical shoe (e.g. P015 and P016 are the same shoe photographed a few seconds apart, §4.3); the paired bootstrap resamples photos, not shoes.
- Phone-test evaluation was done once for experiment 1 (E01–E06); experiment 2 (E07–E12) phone-test numbers are exploratory because the test set has already been seen. The hypotheses were partly contradicted — see §11.4 and §11.6: macro-F1 on phone photos is low for both models (0.30 ResNet-18 / 0.08 scratch CNN), the scratch CNN never accepts a phone photo, and temperature scaling does not remove the phone-domain ECE.

## 17. AI-use statement

AI tools were used for code assistance and documentation; all data collection, labelling and design decisions were made by the author.
