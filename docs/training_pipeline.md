# Training, Evaluation and Analysis Pipeline (Phase 3–5 code)

Neutral record of the code and configuration created for training, evaluation
and post-processing. The phone test set is only used by the final evaluation
(`src/evaluate.py`), after all training is finished.

Status: **in progress** — code written (2026-12-20), local CPU smoke test passed
on synthetic images; GPU training runs E01–E06 pending; all result numbers `TBD`.

## 1. Files

| Path | Purpose |
|---|---|
| `configs/dataset.yaml` | classes, CSV paths, input size 224, letterbox, normalisation, training augmentation |
| `configs/scratch_cnn.yaml` | Model A (scratch CNN): architecture + training settings |
| `configs/resnet18.yaml` | Model B (ResNet-18): two-stage training settings |
| `src/preprocessing.py` | deterministic letterbox transform (`InferenceTransform`), train transform (`TrainTransform`) |
| `src/dataset.py` | datasets from `data/train.csv`, `data/val.csv`, `data/test_manifest.csv` |
| `src/models.py` | `ScratchCNN`, `build_resnet18` (7-class head) |
| `src/inference.py` | batched logit collection, softmax, prediction-row builder |
| `src/utils.py` | seeds, class order, metric functions, bootstrap CIs, environment record |
| `src/calibration.py` | reliability bins, ECE, temperature scaling (validation-only fit) |
| `src/selective_prediction.py` | threshold selection on validation, coverage/selective accuracy |
| `src/train.py` | one training run: config, checkpoints, history, metrics, log row |
| `src/evaluate.py` | final phone-test evaluation (run once per experiment) |
| `src/compare.py` | main comparison tables + confidence intervals from saved predictions |
| `src/plots.py` | figures from saved artifacts |
| `demo.py` | one-command inference demo |
| `requirements.txt` | dependencies (ranges; to be pinned after the first Kaggle run) |

## 2. Preprocessing, models and settings

Defined in `configs/*.yaml` and described in README §8–§10 (architecture, letterbox,
normalisation, augmentation, learning rates, early stopping, experiment matrix).
Code details:
- `InferenceTransform` / `TrainTransform` are picklable classes (DataLoader workers).
- Letterbox rounding: `ceil` (config `letterbox_rounding: round-up`).
- `ScratchCNN`: 390,695 parameters; ResNet-18 (7-class head): 11,180,103 parameters.
- ResNet-18 weights: torchvision `ResNet18_Weights.IMAGENET1K_V1`
  (`https://download.pytorch.org/models/resnet18-f37072fd.pth`).

## 3. Outputs of one training run

`experiments/<experiment_id>/`:
`config.json` (full config + environment), `env.json`
(Python, torch, torchvision, CUDA, GPU, `pip freeze`), `history.json`
(per epoch: train/val loss, val accuracy, val macro-F1, lr, time),
`metrics_val.json`, `val_predictions.csv`, `best.pt`, `last.pt`.
One row is appended to `experiments/experiment_log.csv` (also on failure;
`status` = `failed`, `error.json` written).

Checkpoints (`*.pt`) are not committed (`.gitignore` covers them).

## 4. Final evaluation — run once after all training (plan §17)

`python -m src.evaluate --experiments E01 E02 E03 E04 E05 E06`

Per experiment:
1. check `data/test_manifest.csv` SHA-256 against `labeled_test_set/`;
2. load `best.pt`, run validation (deterministic transform);
3. fit temperature `T` on validation logits only;
4. select selective-prediction threshold `τ` on validation only (temperature-scaled
   probabilities; smallest τ with validation selective accuracy ≥ 0.95, otherwise
   highest selective accuracy among τ with coverage ≥ 0.25);
5. run phone test (same transform), apply `T` and `τ`;
6. metrics: accuracy, macro-F1, macro precision/recall, per-class table, confusion
   matrix (validation + phone test); ECE with 15 bins before/after `T`;
   coverage, selective accuracy, accepted/abstained counts; domain drop;
7. save `predictions/validation/<id>/predictions.csv`,
   `predictions/phone_test/<id>/predictions.csv` (temperature applied) and
   `predictions_T1.csv` (no temperature), `results/<id>/summary.json`.

## 5. Comparison and figures

- `python -m src.compare` → `results/summary.csv`, `results/summary.json`,
  `results/domain_drop_ci.csv` (independent resampling, 5,000 iterations),
  `results/paired_bootstrap_ci.csv` (ResNet-18 − scratch CNN, same phone indices,
  5,000 iterations), `results/tables.md`.
- `python -m src.plots --experiments E01 ... E06` → `reports/figures/`.
- `python demo.py --image <file> --weights experiments/<id>/best.pt` → predicted
  class, probabilities, abstention decision using `T` and `τ`.

## 6. Size-limited runs (decision D33/D34)

`--max-per-class-train N` / `--max-per-class-val M` on `src.train` (or
`max_per_class_train` / `max_per_class_val` keys in the config) take a stratified
per-class subset of the SAME `data/train.csv` / `data/val.csv` rows
(`stratified_cap`, seed 5113; the split files are not modified).

| Stage | Flags | Train | Val | Total |
|---|---|---:|---:|---:|
| Code test / calibration | `--max-per-class-train 600 --max-per-class-val 150` | 4,200 | 1,050 | 5,250 |
| Final runs | `--max-per-class-train 1000 --max-per-class-val 430` | 7,000 | 2,961 | 9,961 |

Recorded in `experiments/<id>/config.json` (`data_limit`), `metrics_val.json`
(`num_train`, `num_val`, `data_limit`) and the log `notes`; `src.evaluate` applies
the same validation cap from the run's `config.json`.

## 7. Verification performed without a GPU

All Python files pass `py_compile` (Python 3.12) and a tree-sitter Python parse.
YAML files parse. Unit tests on the non-torch logic passed (macro-F1, per-class
metrics, confusion matrix, both bootstrap procedures, ECE bins, temperature fit,
threshold selection, letterbox geometry). A CPU smoke test on synthetic images ran
both models end to end (dataset → training epochs → checkpoints → evaluation →
compare tables).

Bugs found and fixed during the smoke test:
1. validation dataset did not return metadata required by prediction collection;
2. `out_dir` was not created before the first checkpoint save;
3. transforms were closures and could not be pickled by DataLoader workers
   (replaced by picklable transform classes);
4. `confidence` string vs float comparison in the accepted column.

## 8. First GPU runs — code test on the ~5,000 subset (Kaggle Tesla T4, 2026-12-20)

Runs: T01 (scratch CNN, 3 epochs) and T02 (ResNet-18, 1 frozen + 1 finetune epoch)
with `--max-per-class-train 600 --max-per-class-val 150` (4,200 train / 1,050 val).
Results and artifacts: `experiments/notes.md`, `experiments/experiment_log.csv`,
`experiments/T01/`, `experiments/T02/`.

Bugs found and fixed on the first GPU runs:
1. `out_dir / "env_" + id + ".json"` path concatenation (operator precedence) —
   changed to an f-string (commit ae88925);
2. the model was never moved to the GPU (`model.to(device)` missing in `train_one`
   and `predict_logits`) — `RuntimeError: Input type ... and weight type ... should
   be the same`; fixed (commit 5c88f9b);
3. experiment log: an interrupted run left the `status` field empty and the YAML
   `experiment_id` was not overwritten by `--experiment-id`; fixed — status is
   `running` → `ok` / `failed` / `interrupted`, `cfg.experiment_id` set from the
   command line.

## 9. Training runs E01–E06 (Kaggle Tesla T4, 2026-12-20)

`--max-per-class-train 1000 --max-per-class-val 430` → 7,000 train / 2,961 val.
Results: `experiments/notes.md`, `experiments/experiment_log.csv`,
`experiments/E01`–`E06`, `notebooks/02_step3_training.ipynb`. Validation macro-F1:
E01 0.6905, E02 0.6966, E03 0.6130 (scratch CNN); E04 0.9179, E05 0.9105,
E06 0.9070 (ResNet-18).

## 9b. Final phone-test evaluation (2026-12-20, run once)

`src.evaluate --experiments E01 ... E06`, `src.compare`, `src.plots` run in the
Kaggle notebook after all training. Outputs: `results/` (per-run `summary.json`,
`summary.csv`, `tables.md`, `domain_drop_ci.csv`, `paired_bootstrap_ci.csv`),
`predictions/validation|phone_test/E0x/predictions.csv` (+ `_T1`), `reports/figures/`.
Numbers: README §11, `experiments/notes.md`. The per-run `summary.json` contains
per-class tables, confusion matrices, reliability bins and coverage curves.

## 10. Pending

- Failure-analysis gallery (≥ 12 phone-test errors grouped by cause).
- `demo.py` test on a new image; publish `best.pt` weights (GitHub Release) and links.
