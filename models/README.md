# Model weights

Trained model checkpoints are **not committed** to this repository (they are
listed in `.gitignore`: `*.pt`, `*.pth`, `*.ckpt`). The best checkpoint of every
reported run is published as an asset of one GitHub Release:
**[weights-v1](https://github.com/KDindin/shoe_classification_project/releases/tag/weights-v1)**.

Each file is a checkpoint saved by `src/train.py`: a `torch.save` dict
`{"model": state_dict, "meta": {model_name, seed, experiment_id, epoch, stage,
val_macro_f1, val_accuracy, classes, model_cfg, dataset_cfg}}`.

## Experiment 1 — main reported results (E01–E06)

| Experiment | Model | Seed | File | Size (bytes) | SHA-256 |
|---|---|---:|---|---:|---|
| E01 | scratch_cnn | 42 | [`E01_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E01_best.pt) | 1,577,205 | `9dbce4859fde4d38236490372a16c55ca1a883f302cde0a4befcd98fb4a1a423` |
| E02 | scratch_cnn | 123 | [`E02_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E02_best.pt) | 1,577,205 | `c19e6fd34e06da809d6a9833caa5e6573fc32d756fba0941228591bf0ddd2e34` |
| E03 | scratch_cnn | 2026 | [`E03_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E03_best.pt) | 1,577,205 | `b7663a70fcd7682e7e7e60ce952cac1f40ae126fbcce271acac14e3567f19e7b` |
| E04 | resnet18 | 42 | [`E04_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E04_best.pt) | 44,795,467 | `990a7cd1fd56d82d0434fe4794eb599afb332174117175215bef8ed5f3578230` |
| E05 | resnet18 | 123 | [`E05_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E05_best.pt) | 44,795,467 | `fe06fb7c4a9e66c8f082af3a3880ac29cb760ddcbfff4804326de68d884c085b` |
| E06 | resnet18 | 2026 | [`E06_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E06_best.pt) | 44,795,467 | `71568997468defadba764105df11cf30afd04b49633d78c485fb1b3e239acff4` |

## Experiment 2 — exploratory phone-test numbers (E07–E12, README §11.5)

| Experiment | Model | Seed | File | Size (bytes) | SHA-256 |
|---|---|---:|---|---:|---|
| E07 | scratch_cnn | 42 | [`E07_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E07_best.pt) | 1,577,077 | `a6564cd7abb3ebd5fed73d778b0086b8bbe5b3c0c15bff6c5adf055b1934b3cb` |
| E08 | scratch_cnn | 123 | [`E08_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E08_best.pt) | 1,577,077 | `0128c67e9dc0da74c248f52efe74c6604da88f55dc26db41f39659c4b1f01926` |
| E09 | scratch_cnn | 2026 | [`E09_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E09_best.pt) | 1,577,077 | `a0bd56c6b9a2a743aa64d8d3d9472ebbda4952ba862015692983273316003854` |
| E10 | resnet18 | 42 | [`E10_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E10_best.pt) | 44,795,403 | `8f43a59922adaa5bf4c384ec912f96b679b5e86d478e5526c6aca5b33709371f` |
| E11 | resnet18 | 123 | [`E11_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E11_best.pt) | 44,795,403 | `e928726d5974e64e1c725314da7edb9a610374691b164ade04e41802c6277de5` |
| E12 | resnet18 | 2026 | [`E12_best.pt`](https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E12_best.pt) | 44,795,403 | `e35d16960292483744554c89965c67a8969c727419f185ec044ee59b97d1d9d1` |

Download example (PowerShell or browser):

```powershell
Invoke-WebRequest -Uri https://github.com/KDindin/shoe_classification_project/releases/download/weights-v1/E04_best.pt -OutFile E04_best.pt
Get-FileHash -Algorithm SHA256 E04_best.pt   # compare with the table above
```

## Usage

```bash
python demo.py --image path/to/shoe.jpg --weights E04_best.pt
```

`demo.py` reads the architecture and class list from the checkpoint `meta`; it
finds the validation-selected temperature and selective threshold in
`results/<experiment_id>/summary.json` (or pass `--summary`). It needs no test
labels.

Verified: with `E01_best.pt`, the same inference path as `demo.py` applied to
30 phone-test images on a local CPU (torch 2.16.0) reproduces the saved E01
`predictions_T1.csv` probabilities with a maximum absolute difference < 1e-3.
