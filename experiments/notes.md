# Experiment Notes

One entry per run (and per research decision), per plan §14. Status: training
runs pending (code written and smoke-tested locally).

## Data phase (done 2026-12-20)

- **dataset_version:** public training data audit + review (src1 13k + src2 15k
  without `Shoe`), see `docs/data_pipeline.md`
- **split_version:** `split_summary.json` — seed 5113, stratified 80/20 per class,
  **21,518 images → 17,214 train / 4,304 val**; test = frozen phone set
  `test-set-v1` (209 images)
- **dataset files:** `data/train.csv`, `data/val.csv`, `data/split_summary.json`,
  `data/cleaning_report.csv`, `data/label_overrides.csv`
- **decisions:** `docs/decisions.md` (D01–D19)

## Training code (2026-12-20, in progress)

- Code: `src/`, `configs/`, `demo.py` — see `docs/training_pipeline.md`.
- Local checks without GPU: compile checks, unit tests on metric / calibration /
  selective-prediction / letterbox logic, CPU smoke test on synthetic images.
- Bugs found and fixed in the smoke test: validation dataset missing metadata;
  missing output directory before first checkpoint save; transforms not picklable
  for DataLoader workers; string/float comparison in the `accepted` column.

## Training data size (2026-12-20)

- Final goal: ≥ 1,000 train images per class, ~10,000 images total (train + val).
- Flags: `--max-per-class-train 1000 --max-per-class-val 430` → 7,000 train /
  2,961 val = 9,961 (stratified subset of the same split files).
- First: code test/calibration run on ~5,000 images:
  `--max-per-class-train 600 --max-per-class-val 150` → 4,200 train / 1,050 val = 5,250.
- Full split in `data/` unchanged (17,214 / 4,304).

## Code-test runs on the ~5,000-image subset (2026-12-20, Kaggle Tesla T4)

Environment (recorded by the runs): Python 3.13.16, torch 2.11.0+cu130,
torchvision 0.26.0+cu130, CUDA 13.0, cuDNN 92700, Tesla T4 14.56 GB,
numpy 2.1.3, Pillow 13.0.0 (full record: `experiments/T01/config.json` env block).
Data: `--max-per-class-train 600 --max-per-class-val 150` → 4,200 train / 1,050 val.

| experiment_id | date | model | seed | epochs | best epoch | val macro-F1 | val acc | time | status | notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| T01 | 2026-12-20 11:43 | scratch_cnn | 42 | 3 | — | — | — | — | failed | `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same` → model not moved to device; fixed (commit 5c88f9b) |
| T01 | 2026-12-20 11:47 | scratch_cnn | 42 | 3 | — | — | — | — | interrupted | run stopped; status was empty in the original log |
| T01 | 2026-12-20 11:48 | scratch_cnn | 42 | 3 | 1 | 0.3768 | 0.4048 | 142.1 s | ok | epoch time 98.1 s (first), 21.8 s, 22.1 s; train_loss 1.6396 → 1.3677 |
| T02 | 2026-12-20 11:52 | resnet18 | 42 | 1 frozen + 1 finetune | 2 (finetune) | 0.8310 | 0.8305 | 44.2 s | ok | epoch time 20.8 s (frozen), 23.2 s (finetune); pretrained weights `resnet18-f37072fd.pth` downloaded |

Artifacts: `experiments/T01/` and `experiments/T02/` (`config.json`, `env.json`,
`history.json`, `metrics_val.json`, `val_predictions.csv`); log rows in
`experiments/experiment_log.csv` (failed, interrupted and ok rows of T01, ok row of T02).
Checkpoints are not committed. Observation: after 3 epochs the scratch CNN is still
early in training (val macro-F1 noisy); ResNet-18 reaches 0.83 macro-F1 after 2 epochs
on the same subset. Tests only — not the reported results.

## Training runs on the ~10,000-image subset (2026-12-20, Kaggle Tesla T4)

Data: `--max-per-class-train 1000 --max-per-class-val 430` → 7,000 train / 2,961 val.
Rows below from `experiments/experiment_log.csv`; artifacts in `experiments/E0x/`
(`config.json`, `env.json`, `history.json`, `metrics_val.json`, `val_predictions.csv`);
notebook: `notebooks/02_step3_training.ipynb`.

| experiment_id | date | model | seed | epochs run | best epoch | train_loss | val_loss | val acc | val macro-F1 | time (s) | status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E01 | 2026-12-20 12:40 | scratch_cnn | 42 | 30 | 27 | 0.8555 | 0.8355 | 0.6910 | 0.6905 | 1192.31 | ok |
| E02 | 2026-12-20 13:00 | scratch_cnn | 123 | 30 | 27 | 0.8479 | 0.8261 | 0.6971 | 0.6966 | 1109.06 | ok |
| E03 | 2026-12-20 13:18 | scratch_cnn | 2026 | 19 (early stop) | 12 | 1.0275 | 0.9584 | 0.6319 | 0.6130 | 701.64 | ok |
| E04 | 2026-12-20 13:30 | resnet18 | 42 | 24 (5 frozen + 19 finetune; early stop) | 17 | 0.0463 | 0.3368 | 0.9176 | 0.9179 | 937.46 | ok |
| E05 | 2026-12-20 13:46 | resnet18 | 123 | 20 (5 frozen + 15 finetune; early stop) | 13 | 0.0670 | 0.3407 | 0.9105 | 0.9105 | 793.00 | ok |
| E06 | 2026-12-20 13:59 | resnet18 | 2026 | 15 (5 frozen + 10 finetune; early stop) | 8 | 0.1714 | 0.2997 | 0.9065 | 0.9070 | 601.31 | ok |

Per-class validation F1 (best checkpoint, from `metrics_val.json`):

| Run | ballet_flat | boat_shoe | boot | brogue | clog | sandal | sneaker |
|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0.57 | 0.60 | 0.96 | 0.57 | 0.52 | 0.95 | 0.66 |
| E02 | 0.58 | 0.60 | 0.96 | 0.65 | 0.49 | 0.96 | 0.64 |
| E03 | 0.53 | 0.50 | 0.94 | 0.55 | 0.24 | 0.91 | 0.61 |
| E04 | 0.91 | 0.88 | 0.99 | 0.91 | 0.85 | 1.00 | 0.89 |
| E05 | 0.88 | 0.85 | 1.00 | 0.92 | 0.85 | 0.99 | 0.88 |
| E06 | 0.89 | 0.86 | 0.99 | 0.91 | 0.82 | 0.99 | 0.88 |

Observations (validation only):
- ResNet-18: mean val macro-F1 0.9118 (0.9179 / 0.9105 / 0.9070, sd 0.0056).
  Scratch CNN: mean val macro-F1 0.6667 (0.6905 / 0.6966 / 0.6130, sd 0.0466).
- Scratch CNN is still improving at the end of its 30 epochs (train_loss keeps
  falling; val macro-F1 fluctuates by ±0.05 between epochs); seed 2026 stopped
  early at epoch 19 (best epoch 12). `boot` and `sandal` (the src2-only classes)
  are by far the easiest; `clog` is the weakest class (0.24–0.52).
- ResNet-18 is close to saturated after ~10 fine-tune epochs (best epochs 8/13/17),
  train loss falls to 0.03–0.17 while val loss rises after the best epoch —
  overfitting; early stopping cut the fine-tune stage in all three seeds.
- All runs used the deterministic flag. These are validation numbers; the
  phone-test evaluation is described below.

## Final phone-test evaluation (2026-12-20, run once after E01–E06)

Command (Kaggle, notebook `02_step3_training.ipynb` cell 19):
`python -m src.evaluate --experiments E01 E02 E03 E04 E05 E06`, then
`python -m src.compare`, `python -m src.plots --experiments E01 ... E06`.
Artifacts: `results/` (`summary.csv`, `tables.md`, `domain_drop_ci.csv`,
`paired_bootstrap_ci.csv`, `E0x/summary.json`), `predictions/validation/E0x/`,
`predictions/phone_test/E0x/`, `reports/figures/`. The `git pull` in that cell
reported local changes (the run outputs exist in the working copy) and was
aborted; evaluation still ran from the already-checked-out code
(5c88f9b; the later commit 9ba8ef3 changed only docs/data).

| Exp | Model | Seed | Val macro-F1 | Phone macro-F1 | Domain drop | T | τ | Phone coverage | Phone selective acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | scratch_cnn | 42 | 0.6905 | 0.0611 | +0.6294 | 0.9547 | 0.8215 | 0.0048 | 0.0000 |
| E02 | scratch_cnn | 123 | 0.6966 | 0.0775 | +0.6192 | 0.9702 | 0.8024 | 0.0000 | 0.0000 |
| E03 | scratch_cnn | 2026 | 0.6130 | 0.0873 | +0.5257 | 1.0620 | 0.8274 | 0.0000 | 0.0000 |
| E04 | resnet18 | 42 | 0.9179 | 0.3061 | +0.6118 | 1.9121 | 0.6050 | 0.6842 | 0.4266 |
| E05 | resnet18 | 123 | 0.9105 | 0.2893 | +0.6212 | 1.7747 | 0.5810 | 0.6555 | 0.4453 |
| E06 | resnet18 | 2026 | 0.9070 | 0.2942 | +0.6129 | 1.2548 | 0.6526 | 0.6459 | 0.3778 |

Paired bootstrap phone macro-F1 (ResNet-18 − scratch CNN, same phone indices):
+0.2450 [0.1840, 0.3009] (seed 42), +0.2118 [0.1575, 0.2642] (123),
+0.2069 [0.1462, 0.2628] (2026).
Domain-drop CI: see `results/domain_drop_ci.csv`.
Phone-test per-class F1 (E04): ballet_flat 0.26, boat_shoe 0.43, boot 0.00,
brogue 0.61, clog 0.42, sandal 0.00, sneaker 0.42. On the phone test the models
never predict `boot` or `sandal` (max predicted probability 0.035 / 0.006 for
E04) although both classes are strong on validation.
Phone ECE (15 bins) before → after temperature: scratch CNN mean 0.2817 → 0.2821,
ResNet-18 mean 0.4740 → 0.3693.
Phone selective prediction: scratch CNN coverage ≈ 0 (validation-selected
threshold 0.80–0.83, almost nothing accepted); ResNet-18 coverage ≈ 0.66 with
selective accuracy ≈ 0.42 (above the ≈ 0.35 overall phone accuracy).

## Experiment 2 — second source for `boot` and `sandal` (2026-12-20, in progress)

Separate experiment (decisions D35–D41, README §11.5). Experiment-1 files and
results are not modified.

- **Reason:** on the phone test `boot` and `sandal` are never predicted (F1 = 0
  in all six runs) although validation F1 is 0.91–1.00; both classes came only
  from `src2` (136 × 102 px thumbnails).
- **New source `src3_noobyogi_shoe`:** `noobyogi0100/shoe-dataset` (CC0); only
  `boots` → `boot`, `sandals` → `sandal`; other 4 classes of that dataset
  ignored.
- **Mix:** balanced old + new (~1:1) for `boot` and `sandal` in train and val;
  new images 80/20 (seed 5113), old `src2` rows sampled to the same count.
  Other 5 classes identical to v1.
- **Code (done, tested locally on synthetic data):**
  `scripts/05_add_new_source.py` (writes `new_source.csv`, `train_v2.csv`,
  `val_v2.csv`, `split_summary_v2.json`, `cleaning_report_v2.csv`),
  `configs/dataset_v2.yaml`, `--dataset-config` in `src.train` (recorded as
  `dataset_config_path` in `experiments/<id>/config.json`), `src.evaluate`
  reads that path.
- **Bug found in the local test:** `len(nt[cls])` on a Counter of counts
  (`TypeError: object of type 'int' has no len()`); fixed — the old-`src2`
  sample size now uses the new train/val list lengths.
- **Pending:** run `scripts/05_add_new_source.py` on Kaggle with the third
  dataset attached, add the v2 data files, train E07–E09 (scratch CNN) and
  E10–E12 (ResNet-18), seeds 42/123/2026, `--dataset-config configs/dataset_v2.yaml`,
  then evaluate once — experimental phone-test numbers (exploratory).

### Experiment 2 — data build on Kaggle (2026-12-20, run 1)

`python scripts/05_add_new_source.py` with all three datasets attached; script
of commit `246e76e`. Printed output: new dataset root
`/kaggle/input/datasets/noobyogi0100/shoe-dataset`, class dirs found twice
(`boots=2` ... — two copies of the class folders inside the dataset, both
scanned), **598 images found (0 broken)**, 586 kept after dropping 12 exact
duplicates inside the new source (same class); 0 cross-class conflicts, 0
overlap with v1 hashes / rels / phone-test hashes. Per class: boot 293 kept
(234 train / 59 val), sandal 293 (234 / 59). Balanced mix: boot and sandal =
234 `src2` + 234 `src3` train, 59 + 59 val; other 5 classes copied from v1.

| class | v1 train | v1 val | v2 train | v2 val |
|---|---:|---:|---:|---:|
| ballet_flat | 1,912 | 478 | 1,912 | 478 |
| boat_shoe | 1,732 | 433 | 1,732 | 433 |
| boot | 3,998 | 1,000 | 468 (234 src2 + 234 src3) | 118 (59 + 59) |
| brogue | 1,524 | 381 | 1,524 | 381 |
| clog | 1,976 | 494 | 1,976 | 494 |
| sandal | 4,000 | 1,000 | 468 (234 src2 + 234 src3) | 118 (59 + 59) |
| sneaker | 2,072 | 518 | 2,072 | 518 |
| **total** | **17,214** | **4,304** | **10,152** | **2,540** |

v2 = 12,692 rows (subset of the v1 pool), seed 5113. New-image val count per
class = `round(293 * 0.2) = 59`; train = the other 234.

**Bug found in the run output:** in `cleaning_report_v2.csv` the `src2` rows
carried the class total in `v2_train` / `v2_val` (`len(old_tr) + len(tr_new)`)
instead of the `src2` part only, so summing sources double-counted boot and
sandal. The split CSVs were correct (468 = 234 + 234). Fixed in
`scripts/05_add_new_source.py` (`v2_train` = `len(old_tr)`, `v2_val` =
`len(old_va)`, synthetic test passes). `split_summary_v2.json` was unaffected.

### Experiment 2 — v2 data files added (2026-12-20)

Re-run of `scripts/05_add_new_source.py` with the fix: new dataset root
`/kaggle/input/datasets/noobyogi0100/shoe-dataset` and rel paths under both
`.../shoeTypeClassifierDataset/training/` (494 rows) and `.../validation/`
(92 rows) — the dataset's own folders were both scanned and its own split is
not used. New images: 213–4100 px wide, 225–4200 px high (median 870 × 1000),
mixed `.jpg` / `.jpeg` / `.png`; 586 kept (293 boots + 293 sandals).

Checks on the downloaded files (all pass):
- `train_v2.csv` 10,152 rows, `val_v2.csv` 2,540 rows; 12,692 unique rel /
  hashes; no hash or rel in both splits; no phone-test hash.
- boot 468 train (234 `src2` + 234 `src3`) / 118 val (59 + 59); sandal the
  same; the other 5 classes identical to `data/train.csv` / `data/val.csv`
  (same rows, same order).
- `src2` rows kept are a deterministic subset of the v1 `src2` rows (train
  from v1 train, val from v1 val); all 586 `new_source.csv` rows are in v2
  exactly once (468 train + 118 val); v2 = v1 rows (12,106) + new rows (586).
- `cleaning_report_v2.csv` now shows `src2` boot/sandal rows as 234 / 59
  (the fix), and its totals 10,152 / 2,540 equal `split_summary_v2.json`
  and the CSV row counts.
- `configs/dataset_v2.yaml` loads with `src.dataset.dataset_cfg` and
  `load_split_csv`: 10,152 / 2,540 rows, 7 classes.

Files committed to `data/`: `new_source.csv`, `train_v2.csv`, `val_v2.csv`,
`split_summary_v2.json`, `cleaning_report_v2.csv` (v1 files untouched).
Runs E07–E12 pending.

## Failure analysis — phone-test error gallery (2026-12-20)

Script `src/failure_gallery.py` (reads the saved predictions of an evaluated
run; no model run): `python -m src.failure_gallery --experiment E04`.
Outputs: `reports/failure_gallery.csv`, `reports/figures/failure_gallery.png`;
per-image cause notes in `reports/failure_gallery_notes.csv` (visual
assignment from the photos).

E04 (ResNet-18, seed 42): 209 phone photos, **135 errors** (82 accepted by the
selective threshold 0.605, 53 abstained). Causes:

| cause | errors | accepted |
|---|---:|---:|
| `src2_only_class` — true class boot (64) or sandal (10) | 74 | 48 |
| `look_alike` — confusable shape / colour / trim | 50 | 31 |
| `cluttered_scene` | 5 | 2 |
| `camera_angle_partial` | 2 | 0 |
| `small_in_frame` | 1 | 0 |
| `other` (P025, P093, P102) | 3 | 1 |

- All 74 boot/sandal photos are errors in every run (E01–E06); no run predicts
  boot or sandal on any photo. Phone-test error counts (of 209): E01 191,
  E02 186, E03 182, E04 135, E05 136, E06 138 (counted from the
  `predictions.csv` files).
- The gallery figure shows up to 6 errors per cause group (sorted by confidence
  within the group). It is built for E04 only; the scratch-CNN runs use the
  same notes file by image ID. README §11.6 has the tables and observations.

## Reproducibility check from saved predictions (2026-12-20)

Re-computed from `predictions/*/E0x/predictions_T1.csv` with
`src.utils.macro_f1`, `domain_drop_bootstrap`, `paired_bootstrap_f1` (same code
as `src/compare.py`): validation / phone macro-F1, domain-drop point and CI,
paired bootstrap CI — all equal the README §11.1 tables and
`results/*.csv` (e.g. E04 phone 0.3061, drop +0.6118 [0.5587, 0.6727];
E01→E04 paired +0.2450 [0.1840, 0.3009]). The reported numbers are
reproducible from the saved prediction files alone.

## Requirements checklist items closed (2026-12-21)

- README 4.3 "Labeled examples (test set)": four real photos (P015, P016, P044,
  P136) with the ambiguity and the rule applied; same table in
  `docs/labeling_guidelines.md`. P015/P016 are the same physical shoe a few
  seconds apart (kept as two photos). No test label changed.
- README 15 privacy wording fixed (the "still needs a visual review" note was
  stale: the review was done 2026-12-20; 0/209 files carry GPS metadata).
- README 11.4b "Negative results" added (temperature scaling does not fix the
  scratch CNN phone ECE; selective coverage about 0 for the scratch CNN; ResNet
  selective accuracy about 42 %; E03 weak seed; boot/sandal never predicted;
  T01 device bug; upscaling/background rejected).
- README 16 and `docs/data_cleaning.md` 2.1: near-duplicate policy written down
  (exact SHA-256 only, no perceptual grouping; test set has repeated views of
  one shoe; paired bootstrap resamples photos).
- `docs/decisions.md` Pending list updated (gallery done; E07-E12, demo test,
  weights release, report and slides still pending).

## Experiment 2 - runs E07-E12 and evaluation (2026-12-20, Kaggle Tesla T4)

Notebook `notebooks/03_experiment2_new_source.ipynb` (fresh clone at commit
`d348195`, the v2 data present; script `05_add_new_source.py` re-run in the
notebook: same 586 kept, 10,152 / 2,540). Training data v2, configs
`scratch_cnn.yaml` / `resnet18.yaml` unchanged, `--dataset-config
configs/dataset_v2.yaml`, no size-limit flags. `src.evaluate` (validation =
`data/val_v2.csv`, 2,540 rows -> T, tau) then `src.plots` for E07-E12.
Artifacts: `experiments/E07..E12` (config, env, history, metrics_val,
val_predictions - as E01-E06; no .pt), `results/E07..E12/summary.json`,
`predictions/{validation,phone_test}/E07..E12`, `reports/figures/E07_*..E12_*`
(48 PNGs). `experiment_log.csv` is the file from the experiment-2 output
folder (`experiment2_full_run_outputs/experiment_log.csv`, written by
`src/train.py` during the Kaggle run): rows E10-E12 and E07-E09 were appended
by `src/train.py` in the run order; the T01/T02/E01-E06 rows in it are
identical to the committed experiment-1 log.

| Exp | Model | Seed | epochs run | best ep | val F1 | phone F1 | drop | T | tau | phone cov | phone sel acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E07 | scratch_cnn | 42 | 21 (early stop) | 14 | 0.5708 | 0.0929 | +0.4779 | 1.0918 | 0.9351 | 0.0000 | 0.0000 |
| E08 | scratch_cnn | 123 | 19 (early stop) | 12 | 0.5478 | 0.0938 | +0.4540 | 1.0577 | 0.9285 | 0.0000 | 0.0000 |
| E09 | scratch_cnn | 2026 | 29 (early stop) | 22 | 0.6006 | 0.1185 | +0.4821 | 1.0608 | 0.8942 | 0.0000 | 0.0000 |
| E10 | resnet18 | 42 | 25 (5+20, early stop) | 18 | 0.9124 | 0.4276 | +0.4848 | 1.9206 | 0.6803 | 0.4163 | 0.6322 |
| E11 | resnet18 | 123 | 25 (5+20, early stop) | 23 | 0.9073 | 0.4301 | +0.4772 | 2.0061 | 0.6961 | 0.4115 | 0.5698 |
| E12 | resnet18 | 2026 | 23 (5+20, early stop) | 16 | 0.9063 | 0.3237 | +0.5826 | 1.8760 | 0.6500 | 0.6220 | 0.5538 |

Means (SD): scratch val 0.5731 (0.0265) phone 0.1017 (0.0145) drop +0.4713
(0.0152); resnet val 0.9087 (0.0033) phone 0.3938 (0.0607) drop +0.5149
(0.0588). Paired bootstrap (phone, ResNet - scratch, same seed, 5,000 iters):
seed 42 +0.3347 [0.2610, 0.4028]; 123 +0.3362 [0.2549, 0.4105]; 2026 +0.2052
[0.1297, 0.2818]. Domain drop CI: E07 [0.4362, 0.5182], E08 [0.4144, 0.4935],
E09 [0.4372, 0.5263], E10 [0.4233, 0.5529], E11 [0.4097, 0.5537],
E12 [0.5169, 0.6584]. Re-computed from predictions_T1.csv - equals summary.json.

- boot phone F1 0.00 -> 0.53 / 0.55 / 0.64 (resnet); predictions boot 46 / 73 /
  110 (was 0); hop. sandal phone F1 0.00 -> 0.07 / 0.19 / 0.13.
- scratch CNN unchanged: never predicts boot/sandal on phone photos, coverage 0.
- validation is a different set than experiment 1 (2,540 rows: src2 part of
  boot/sandal reduced 430->59, src3 59 added) - val macro-F1 not directly comparable.
- resnet T 1.88-2.01, phone ECE after 0.18-0.30 (mean 0.22; exp1 0.37).
- No failures: all six runs status ok.

## Deliverables progress (2026-12-21)

- Weights: GitHub Release `weights-v1` created
  (https://github.com/KDindin/shoe_classification_project/releases/tag/weights-v1)
  with 12 assets `E01_best.pt` ... `E12_best.pt` (best checkpoints of the
  reported runs from `experiment1_test&full_run_outputs/full_run1/experiments`
  and `experiment2_full_run_outputs/experiments`). Links + SHA-256 in
  `models/README.md` (decision D43). `.pt` files are not in Git.
- Demo test (decision D44): `demo.py --image labeled_test_set/boot/20261216_210426.jpg
  --weights E04_best.pt --device cpu` (local, torch 2.16.0+cpu) printed
  `sneaker 0.8003 >= tau 0.6050 (accepted)` - the same as the saved E04
  phone-test prediction for P113; the demo is a wrong but accepted prediction
  (true class boot), the typical experiment-1 boot error. README 14.4.
- Release weights checked against saved predictions: E01_best.pt on 30
  phone-test images reproduced `predictions/phone_test/E01/predictions_T1.csv`
  with max abs difference < 1e-3.
- Experiment 3 (augmentation on the new source): not done - out of time
  (decisions Pending list).
- Report and slides: kept **local, not committed** (decision D45). Second
  revision (2026-12-21): shorter, key points only (report 2 pages; slides 5,
  bullets and figures, 3-min talk); AI-use statement is the initial sentence
  only: "AI tools were used for code assistance and documentation; all data
  collection, labelling and design decisions were made by the author."
- Reproduction snippets for the defense checked in the repo root with the local
  venv: E04 phone macro-F1 0.3061, E04 drop +0.6118 [0.5587, 0.6727], paired
  seed 42 +0.2450 [0.1840, 0.3009] - same as the saved files.
- Defense prep sheet (not in the repo): `defense_prep.md` in the project folder.
