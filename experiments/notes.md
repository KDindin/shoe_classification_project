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
Rows below come from `experiments/experiment_log.csv`; artifacts
(`experiments/E0x/`) pending.

| experiment_id | date | model | seed | epochs | best epoch | train_loss | val_loss | val acc | val macro-F1 | time (s) | status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E01 | 2026-12-20 12:40 | scratch_cnn | 42 | 30 | 27 | 0.8555 | 0.8355 | 0.6910 | 0.6905 | 1192.31 | ok |
| E02 | 2026-12-20 13:00 | scratch_cnn | 123 | 30 | 27 | 0.8479 | 0.8261 | 0.6971 | 0.6966 | 1109.06 | ok |
| E03 | 2026-12-20 13:18 | scratch_cnn | 2026 | 30 | 12 | 1.0275 | 0.9584 | 0.6319 | 0.6130 | 701.64 | ok |
| E04 | — | resnet18 | 42 | — | — | — | — | — | — | — | pending |
| E05 | — | resnet18 | 123 | — | — | — | — | — | — | — | pending |
| E06 | — | resnet18 | 2026 | — | — | — | — | — | — | — | pending |
