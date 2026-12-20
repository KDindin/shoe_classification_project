"""DSSC5113 Final Project — shoe classification under domain shift.

Modules:
  preprocessing.py        deterministic letterbox inference transform + train augmentation
  dataset.py              split-CSV and phone-test-manifest PyTorch datasets
  models.py               ScratchCNN and ResNet-18 builders
  inference.py            batched logit collection, softmax, prediction rows
  utils.py                seeds, metrics, bootstrap CIs, environment record
  train.py                training one model/seed run -> experiments/<id>/
  evaluate.py             final phone-test evaluation (run once) + metrics/CI/plots
  calibration.py          ECE, reliability bins, temperature scaling (validation-only fit)
  selective_prediction.py threshold selection on validation, coverage curves
"""
