# Kaggle notebooks (completed, with run outputs)

Completed Kaggle notebooks are kept in the repository as a record of the runs
(code cells + the outputs produced in Kaggle). They document the actual runs;
the code itself lives in `scripts/`, `src/`, `configs/`.

| Notebook | Step | Content |
|---|---|---|
| `01_step2_data_preparation.ipynb` | Phase 2 (data) | public-data audit, review-pack export, label-override upload, final train/validation split — cells and outputs of the actual run |
| `02_step3_training.ipynb` | Phase 3–5 (training, evaluation) | clone repo → install → code-test runs T01/T02 (~5,000 subset) → training runs E01–E06 (~10,000 subset) → final phone-test evaluation (`src.evaluate`), `src.compare`, `src.plots` → zip of outputs — cells and outputs of the actual Kaggle run |

## How the notebooks were run

- Kaggle notebook, both public datasets added via **+ Add Input**:
  `utkarshsaxenadn/shoes-classification-dataset-13k-images`,
  `hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images`.
- The Step 2 notebook ran the data-phase scripts as cells (the scripts are in
  `scripts/` in run order).
- The Step 3 notebook cloned the repository (`git clone`), installed
  `requirements.txt`, and ran `python -m src.train ...` for T01, T02 and E01–E06
  (GPU: Tesla T4).

## Pending

- Failure-analysis gallery notebook (if produced separately).

## Updating the notebooks after a run

Download the executed notebook from Kaggle (File → Download notebook) and
replace the file here; the outputs stay in the file. Checkpoints (`*.pt`) are
not in the notebooks and are not committed.
