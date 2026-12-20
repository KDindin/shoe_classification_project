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

## Training / evaluation decisions (2026-12-20, Phase 3 code)

| # | Date | Decision | Why / evidence | Where recorded |
|---:|---|---|---|---|
| D20 | 2026-12-20 | Scratch CNN: 4 blocks Conv3×3 + BatchNorm + ReLU + MaxPool2×2, channels 32/64/128/256, GAP, Dropout 0.4, Linear 256→7; random init | plan §7.1 | `src/models.py`, `configs/scratch_cnn.yaml` |
| D21 | 2026-12-20 | ResNet-18 uses torchvision `ResNet18_Weights.IMAGENET1K_V1`; final `fc` replaced by Linear(512→7); two stages: 5 epochs frozen head (lr 1e-3), then 20 epochs full fine-tune (lr 1e-4) | plan §7.2–7.4 | `src/models.py`, `configs/resnet18.yaml` |
| D22 | 2026-12-20 | ImageNet normalisation used for BOTH models (same deterministic pipeline) | plan §5.3 allows it; one preprocessing pipeline for the comparison | `configs/dataset.yaml`, `src/preprocessing.py` |
| D23 | 2026-12-20 | Letterbox: scale `min(224/w,224/h)`, size `ceil(w*s)×ceil(h*s)`, bilinear, centred on black canvas | plan §5.2: no centre crop | `src/preprocessing.py` |
| D24 | 2026-12-20 | Training augmentation `moderate_v1`: RandomResizedCrop(0.8–1.0, ratio 0.9–1.1), horizontal flip p=0.5, rotation ±10°, ColorJitter(0.2/0.2/0.2/0.02); validation/test none | plan §7.5 | `configs/dataset.yaml` |
| D25 | 2026-12-20 | Optimizer AdamW; scratch CNN lr 1e-3, 30 epochs; ResNet-18 weight decay 1e-4; batch 32; unweighted cross-entropy | plan §7.4 starter values | `configs/*.yaml` |
| D26 | 2026-12-20 | Early stopping: validation macro-F1, patience 7, min_delta 0.0005; best checkpoint = highest validation macro-F1 across all epochs | plan §7.4 validation-based selection | `src/train.py` |
| D27 | 2026-12-20 | Deterministic mode on (`torch.use_deterministic_algorithms(warn_only=True)`, `cudnn.deterministic=True`); seeds 42/123/2026; environment + `pip freeze` saved per run | plan §8, §9.4 | `src/utils.py`, `experiments/<id>/env*.json` |
| D28 | 2026-12-20 | Temperature scaling: one scalar `T` fitted by NLL minimisation (L-BFGS) on validation logits only; applied to phone-test logits | plan §11.3 | `src/calibration.py` |
| D29 | 2026-12-20 | ECE: 15 equal confidence bins, `bin = clip(floor(conf*15), 0, 14)`, `conf == 1.0` in last bin | plan §11.2 | `src/calibration.py` |
| D30 | 2026-12-20 | Selective threshold `τ` on temperature-scaled validation probabilities: smallest `τ` with validation selective accuracy ≥ 0.95, else highest selective accuracy among `τ` with coverage ≥ 0.25 | plan §12: threshold on validation only | `src/selective_prediction.py` |
| D31 | 2026-12-20 | Bootstrap CIs: 5,000 iterations, seed 5113, percentile 2.5/97.5; paired (same phone indices) for ResNet−scratch, independent resampling for domain drop | plan §10.4–10.5 | `src/utils.py`, `src/compare.py` |
| D32 | 2026-12-20 | `requirements.txt` pinned to the versions recorded by the first Kaggle GPU run (`env.json` → `pip_freeze`: torch 2.11.0, torchvision 0.26.0, numpy 2.1.3, Pillow 13.0.0, scikit-learn 1.6.1, PyYAML 6.0.3, pandas 2.3.3, matplotlib 3.10.0, seaborn 0.13.2, scipy 1.16.3, tqdm 4.67.3) | exact versions in a run record | `requirements.txt` |
| D33 | 2026-12-20 | Reported runs use a **stratified per-class subset** of the same split files: ≥ 1,000 train images per class, ~10,000 images total including validation (`--max-per-class-train 1000 --max-per-class-val 430` → 7,000 train / 2,961 val = 9,961). Full split (17,214 / 4,304) remains in `data/` | time constraints; class-balanced; split files untouched | `src/dataset.py` (`stratified_cap`), README §7, §14.2 |
| D34 | 2026-12-20 | A smaller ~5,000-image subset (600 train + 150 val per class → 5,250) is used first to test and calibrate the code before the final ~10,000 runs | validate code and timing cheaply | README §14.2 |

## Experiment 2 decisions (2026-12-20, after the experiment-1 phone-test evaluation)

| # | Date | Decision | Why / evidence | Where recorded |
|---:|---|---|---|---|
| D35 | 2026-12-20 | **Experiment 2 is a separate experiment**: experiment-1 results and files (E01–E06, `data/train.csv`, `data/val.csv`, `configs/dataset.yaml`, `results/`) stay as they are; experiment-2 data, runs and results have their own files (E07–E12, `*_v2`, `configs/dataset_v2.yaml`) and are reported separately | experiment-1 results are the main reported results; the change is logged on its own | README §11.5, this table |
| D36 | 2026-12-20 | New data source `src3_noobyogi_shoe` = `noobyogi0100/shoe-dataset` (CC0); **only `boots` → `boot` and `sandals` → `sandal`** are used; its `flip_flops`, `loafers`, `sneakers`, `soccer_shoes` are ignored | in experiment 1 `boot`/`sandal` came only from `src2` (136×102 px) and were never predicted on phone photos (phone F1 = 0 in every run) | `scripts/05_add_new_source.py`, README §11.5 |
| D37 | 2026-12-20 | `boot` and `sandal`: **balanced old + new mix** (~1:1) in train and in val — new images 80/20 (seed 5113), old `src2` rows sampled to the same count (seed 5113). Keeping all 1,000 old rows would leave `src2` at about 3:1 over the new images. Other 5 classes unchanged from v1 | the old source stays the dominant style if all old rows are kept | `scripts/05_add_new_source.py`, `data/split_summary_v2.json` |
| D38 | 2026-12-20 | Experiment 2 runs **both models, same 3 seeds**: E07–E09 scratch CNN (42/123/2026) and E10–E12 ResNet-18 (42/123/2026), same model configs as experiment 1, no size-limit flags | same design as experiment 1 (both models, same seeds) | README §11.5, §14.3b |
| D39 | 2026-12-20 | `src.train` gets `--dataset-config` (default `configs/dataset.yaml`) and records the path in `experiments/<id>/config.json`; `src.evaluate` reads it from there | v2 runs use `data/val_v2.csv` for validation metrics, temperature and threshold without changing the experiment-1 default | `src/train.py`, `src/evaluate.py` |
| D40 | 2026-12-20 | Experiment-2 phone-test numbers are **exploratory** | the phone test has already been evaluated once (experiment 1), so it is no longer a strictly unseen test | README §11.5 |
| D41 | 2026-12-20 | Not done: upscaling `src2` images and synthetic background replacement of `src2` images | upscaling 136×102 adds no new pixels (no new detail); background replacement keeps the low-detail object and changes the source style the model is tested against | README §11.5 |
| D42 | 2026-12-22 | Experiment 2 is **complete**: runs E07–E12 evaluated (Kaggle Tesla T4, 2026-12-20); artifacts committed without weights (`.pt` files stay out of the repo). No further data change made - the experiment-1 numbers (E01–E06) remain the main reported results; experiment-2 phone numbers are exploratory (D40) | results in README §11.5; `experiments/E07…E12`, `results/E07…E12`, `predictions/*/E07…E12`, `notebooks/03_experiment2_new_source.ipynb` | README §11.5, `experiments/notes.md` |

## Deliverables decisions

| # | Date | Decision | Why / evidence | Where recorded |
|---:|---|---|---|---|
| D43 | 2026-12-21 | Model weights are published as **one GitHub Release `weights-v1`** (12 assets `E01_best.pt` … `E12_best.pt`, the best checkpoint of every reported run; no `last.pt`, no test-run T01/T02 checkpoints); the `.pt` files stay out of Git history | deliverable "a link to trained weights" without large files in Git; same asset set for both experiments | `models/README.md` (links, sizes, SHA-256) |
| D44 | 2026-12-21 | One-command demo tested locally on a phone photo with the release checkpoint `E04_best.pt`; the printed probabilities equal the saved E04 phone-test prediction for that photo | proves the demo path matches the final evaluation and the released weights are the evaluated ones | README §14.4 |
| D45 | 2026-12-21 | Report = `reports/final_report.pdf` (2 pages: what was done, architectures/loss/system design, experiments and results with CIs, error analysis, negative results, reproducibility, AI-use statement); slides = `slides/defense.pptx` (5 slides) with `slides/defense.pdf` copy; both built from the saved result files; **not committed to GitHub** (kept local for the Teams submission) | required deliverables: PDF 1–2 pages, at most 5 slides | `reports/`, `slides/` |
| D46 | 2026-12-21 | Experiment 3 (augmentation on the new source) **not done** — out of time; recorded as an open option, not a result | experiment-2 results already answer the boot/sandal question (§11.5) | this table, README §11.5 |

## Pending

- Nothing for the submission. Open option (not required): experiment 3 (augmentation on the new source).
- Near-duplicate (perceptual) check on the training data — optional, not done (only exact SHA-256 dedup was done).
