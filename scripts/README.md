# `scripts/` — Data pipeline scripts in the order they are run

Every script here is a verbatim copy of what was actually run (2026-12-20) for
the Phase 2 public-data work. Full results and the printed run logs are in
[`docs/data_pipeline.md`](../docs/data_pipeline.md).

| Order | Script | Where it runs | Purpose | Main output |
|---:|---|---|---|---|
| 1 | `01_audit_public_data.py` | Kaggle notebook (both datasets added via **+ Add Input**) | discover both datasets, map source classes → 7 project classes, SHA-256 dedup report, broken-image check, contact sheets | `/kaggle/working/audit/` (`all_images.csv`, `dedup_report.csv`, `match_report.csv`, `class_counts.csv`, `sample_sheet_*.png`, `mapping_proposal.json`, `structure.txt`) |
| 2 | `02_export_review_pack.py` | Kaggle notebook | zip all class images (+ `files.csv`, `manifest.csv`) for a **local** label review (input is read-only on Kaggle) | `/kaggle/working/review_pack/review_pack.zip` (~300 MB) |
| 3a | `03_build_overrides_from_deletions.ps1` | Author's Windows PC (PowerShell) | after deleting mislabelled pictures locally, compare `files.csv` with what is still on disk → `exclude` rows | `data/label_overrides.csv` (559 rows) |
| 3b | `03_build_overrides_from_deletions.py` | any PC with Python | Python twin of 3a (same logic) | `label_overrides.csv` |
| 4 | `04_build_trainval_split.py` | Kaggle notebook | map → apply overrides → SHA-256 dedup → drop cross-class conflicts → stratified 80/20 (seed 5113) | `/kaggle/working/split/` (`train.csv`, `val.csv`, `split_summary.json`, `cleaning_report.csv`) |
| 5 | `05_add_new_source.py` | Kaggle notebook (exp. 2; three datasets added) | new source `noobyogi0100/shoe-dataset` (`boots` → `boot`, `sandals` → `sandal` only) → PIL verify + SHA-256 → drop exact duplicates / same-bytes groups / phone-test hashes → new images 80/20 → old `src2` rows sampled to the same count (1:1) → other 5 classes copied from v1; v1 files untouched | `/kaggle/working/split_v2/` (`new_source.csv`, `train_v2.csv`, `val_v2.csv`, `split_summary_v2.json`, `cleaning_report_v2.csv`) |
| – | `deprecated_review_label_noise_sheets.py` | Kaggle notebook | **not used** — first attempt at the review via contact sheets of every class (87+ sheets per class), abandoned as unusable | – |

## Typical session (Kaggle)

```python
# cell 1
# paste scripts/01_audit_public_data.py    -> run
# cell 2
# paste scripts/02_export_review_pack.py   -> run  (download review_pack.zip)
# cell 3  (after local review: see 03 and data/label_overrides.csv)
# paste scripts/04_build_trainval_split.py -> run  (download split/* into data/)
```

## Notes

- The scripts use `/kaggle/input` and `/kaggle/working` paths — run them in a
  Kaggle notebook (or symlink those paths).
- `data/label_overrides.csv` must be UTF-8; the local PowerShell script writes
  it without a BOM and the split script reads with `utf-8-sig` (tolerates a BOM).
- The split script finds `label_overrides.csv` automatically at
  `/kaggle/working/label_overrides.csv`, `/kaggle/working/input/label_overrides.csv`,
  or anywhere under `/kaggle/input/**/label_overrides.csv` (e.g. uploaded as a
  Kaggle dataset).
- Raw datasets are never committed; they are re-downloaded from Kaggle
  (see `docs/data_sources.md`).
- `05_add_new_source.py` reads the v1 split from the cloned repository
  (`<repo>/data/train.csv`, `val.csv`, `test_manifest.csv`; repo path as the
  first argument, default `/kaggle/working/shoe_classification_project`) and
  looks for the new dataset under `/kaggle/input/datasets/noobyogi0100/*`
  (fallback: any `shoeTypeClassifierDataset` folder under `/kaggle/input`).
  It was tested locally on synthetic data only; the first real run is on Kaggle.
