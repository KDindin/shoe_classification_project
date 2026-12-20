# Model weights

Trained model checkpoints are **not committed** to this repository (they are
listed in `.gitignore`: `*.pt`, `*.pth`, `*.ckpt`).

After the training runs, the best checkpoints are published as GitHub Releases
and a download link is recorded here. Expected files (per experiment id):

| Experiment | Model | Seed | File | Where |
|---|---|---:|---|---|
| E01 | scratch_cnn | 42 | `E01/best.pt` | GitHub Release (TBD) |
| E02 | scratch_cnn | 123 | `E02/best.pt` | GitHub Release (TBD) |
| E03 | scratch_cnn | 2026 | `E03/best.pt` | GitHub Release (TBD) |
| E04 | resnet18 | 42 | `E04/best.pt` | GitHub Release (TBD) |
| E05 | resnet18 | 123 | `E05/best.pt` | GitHub Release (TBD) |
| E06 | resnet18 | 2026 | `E06/best.pt` | GitHub Release (TBD) |

A checkpoint saved by `src/train.py` is a `torch.save` dict:
`{"model": state_dict, "meta": {model_name, seed, experiment_id, epoch, stage,
val_macro_f1, val_accuracy, classes, model_cfg, dataset_cfg}}`.

Download link and checksums: to be filled after the Kaggle runs.

Usage:

```bash
python demo.py --image path/to/shoe.jpg --weights path/to/best.pt
```
