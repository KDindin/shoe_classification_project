# Experiment Notes

One entry per run (and per research decision), per plan §14. No training run has
been executed yet.

## Data phase (done 2026-12-20)

- **dataset_version:** public training data audit + review (src1 13k + src2 15k
  without `Shoe`), see `docs/data_pipeline.md`
- **split_version:** `split_summary.json` — seed 5113, stratified 80/20 per class,
  **21,518 images → 17,214 train / 4,304 val**; test = frozen phone set
  `test-set-v1` (209 images)
- **dataset files:** `data/train.csv`, `data/val.csv`, `data/split_summary.json`,
  `data/cleaning_report.csv`, `data/label_overrides.csv`
- **decisions:** `docs/decisions.md` (D01–D19)

## Training runs

_(to be filled: experiment_id, what changed, expected effect, result, next decision)_

| experiment_id | date | model | seed | val_macro_f1 | status | notes |
|---|---|---|---:|---:|---|---|
| — | — | — | — | — | not started | — |
