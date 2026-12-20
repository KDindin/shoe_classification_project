# Kaggle notebooks (completed, with run outputs)

Completed Kaggle notebooks are kept in the repository as a record of the runs
(code cells + the outputs produced in Kaggle). They document the actual runs;
the code itself lives in `scripts/`, `src/`, `configs/`.

| Notebook | Step | Content |
|---|---|---|
| `01_step2_data_preparation.ipynb` | Phase 2 (data) | public-data audit, review-pack export, label-override upload, final train/validation split — cells and outputs of the actual run |
| `02_step3_training.ipynb` | Phase 3–5 (training, evaluation) | clone repo → install → code-test runs T01/T02 (~5,000 subset) → training runs E01–E06 (~10,000 subset) → final phone-test evaluation (`src.evaluate`), `src.compare`, `src.plots` → zip of outputs — cells and outputs of the actual Kaggle run |
| `03_experiment2_new_source.ipynb` | Experiment 2 (new `boot`/`sandal` source) | clone repo → `scripts/05_add_new_source.py` (v2 split: 10,152 train / 2,540 val) → copy to `data/` → training runs E10–E12 (ResNet-18) and E07–E09 (scratch CNN) with `--dataset-config configs/dataset_v2.yaml` → `src.evaluate` + `src.plots` for E07–E12 → zip of outputs — cells and outputs of the actual Kaggle run (2026-12-20) |

## How the notebooks were run

- Kaggle notebook, both public datasets added via **+ Add Input**:
  `utkarshsaxenadn/shoes-classification-dataset-13k-images`,
  `hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images`.
- The Step 2 notebook ran the data-phase scripts as cells (the scripts are in
  `scripts/` in run order).
- The Step 3 notebook cloned the repository (`git clone`), installed
  `requirements.txt`, and ran `python -m src.train ...` for T01, T02 and E01-E06
  (GPU: Tesla T4).
- The experiment-2 notebook (2026-12-20, Tesla T4) used the same three public
  datasets (the two above **plus** `noobyogi0100/shoe-dataset`), ran
  `scripts/05_add_new_source.py`, then `python -m src.train ...
  --dataset-config configs/dataset_v2.yaml` for E10–E12 and E07–E09, then
  `src.evaluate` and `src.plots` for E07–E12. It worked from a fresh clone at
  commit `d348195` (v2 data present).

## Notes

- No separate notebook for the failure-analysis gallery: the gallery script `src/failure_gallery.py` runs locally from the saved predictions (`reports/failure_gallery.csv`, `reports/figures/failure_gallery.png`).

## Updating the notebooks after a run

Download the executed notebook from Kaggle (File → Download notebook) and
replace the file here; the outputs stay in the file. Checkpoints (`*.pt`) are
not in the notebooks and are not committed.
