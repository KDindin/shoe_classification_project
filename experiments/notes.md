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

## Training runs

_Pending — one entry per run: what changed, expected effect, result, next decision._

| experiment_id | date | model | seed | val_macro_f1 | status | notes |
|---|---|---|---:|---:|---|---|
| E01 | — | scratch_cnn | 42 | — | pending | — |
| E02 | — | scratch_cnn | 123 | — | pending | — |
| E03 | — | scratch_cnn | 2026 | — | pending | — |
| E04 | — | resnet18 | 42 | — | pending | — |
| E05 | — | resnet18 | 123 | — | pending | — |
| E06 | — | resnet18 | 2026 | — | pending | — |
