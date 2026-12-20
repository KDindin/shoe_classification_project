# Kaggle notebooks (completed, with run outputs)

Completed Kaggle notebooks are kept in the repository as a record of the runs
(code cells + the outputs produced in Kaggle). They document the actual runs;
the code itself lives in `scripts/`, `src/`, `configs/`.

| Notebook | Step | Content |
|---|---|---|
| `01_step2_data_preparation.ipynb` | Phase 2 (data) | public-data audit, review-pack export, label-override upload, final train/validation split — cells and outputs of the actual run |

## How the notebooks were run

- Kaggle notebook, both public datasets added via **+ Add Input**:
  `utkarshsaxenadn/shoes-classification-dataset-13k-images`,
  `hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images`.
- The Step 2 notebook ran the data-phase scripts as cells (the scripts are in
  `scripts/` in run order).

## Pending

- The Step 3 training / evaluation notebook is added after the runs are complete
  (completed notebooks with outputs only).

## Updating the notebooks after a run

Download the executed notebook from Kaggle (File → Download notebook) and
replace the file here; the outputs stay in the file. Checkpoints (`*.pt`) are
not in the notebooks and are not committed.
