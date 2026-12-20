"""Inference helpers shared by training (validation), evaluation and the demo.

Collects logits for a dataset in batches and derives probabilities, predicted
classes and confidences from them.  The same code path is used for validation,
phone test and the demo so the deterministic preprocessing is identical.
"""
from __future__ import annotations

import numpy as np

from .utils import CLASSES


def _collated_to_items(meta, n: int) -> list:
    """Convert a DataLoader-collated dict-of-lists/tensors (n items) to list[dict]."""
    items = [dict() for _ in range(n)]
    if isinstance(meta, dict):
        for k, v in meta.items():
            if isinstance(v, (list, tuple)):
                seq = list(v)
            elif hasattr(v, "tolist"):
                seq = v.tolist()
                if not isinstance(seq, list):
                    seq = [seq] * n
            else:
                seq = [v] * n
            for i in range(n):
                items[i][k] = seq[i]
        return items
    if isinstance(meta, (list, tuple)):
        return list(meta)
    return [{"meta": meta} for _ in range(n)]


def predict_logits(model, dataset, batch_size: int = 64, device=None, num_workers: int = 4):
    """Run the model over `dataset`; return (logits ndarray [N,C], metas list[dict]).

    The dataset must return (x, y, meta) (return_meta=True in the dataset).
    """
    import torch
    from torch.utils.data import DataLoader

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    model.to(device)
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    all_logits, all_meta = [], []
    with torch.no_grad():
        for batch in loader:
            x, y, meta = batch
            x = x.to(device, non_blocking=True)
            logits = model(x)
            all_logits.append(logits.detach().cpu().float().numpy())
            all_meta.extend(_collated_to_items(meta, len(x)))
    logits = (
        np.concatenate(all_logits, axis=0)
        if all_logits
        else np.zeros((0, len(CLASSES)), dtype=np.float32)
    )
    return logits, all_meta


def logits_to_prob(logits, temperature: float = 1.0) -> np.ndarray:
    """Softmax with optional temperature scaling (plan 11.3): p = softmax(z / T)."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def probs_to_predictions(probs):
    """Returns (predicted index array, confidence = max probability)."""
    probs = np.asarray(probs)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    return pred.astype(int), conf.astype(float)


def prediction_rows(meta, probs, model_name: str, seed: int, temperature: float = 1.0) -> list:
    """Build the plan-17 prediction CSV rows.

    Columns: image_id, true_label, predicted_label, confidence, prob_<class> (7),
             accepted, model, seed, temperature.
    `accepted` is left blank here and filled by the selective-prediction step.
    """
    pred, conf = probs_to_predictions(probs)
    rows = []
    for i, m in enumerate(meta):
        label_idx = m.get("label", None)
        true_label = CLASSES[int(label_idx)] if label_idx is not None else ""
        row = {
            "image_id": m.get("image_id", m.get("rel", str(i))),
            "true_label": true_label,
            "predicted_label": CLASSES[int(pred[i])],
            "confidence": f"{conf[i]:.6f}",
        }
        for c, cname in enumerate(CLASSES):
            row[f"prob_{cname}"] = f"{float(probs[i, c]):.6f}"
        row["accepted"] = ""
        row["model"] = model_name
        row["seed"] = seed
        row["temperature"] = f"{temperature:.4f}"
        rows.append(row)
    return rows
