"""One-command inference demo (plan section 16).

Usage:
    python demo.py --image path/to/shoe.jpg --weights path/to/best.pt
    python demo.py --image photo.jpg --weights weights/resnet18_E04_best.pt --summary results/E04/summary.json

What it does:
  1. loads the model (architecture taken from the checkpoint meta) and the class list
  2. loads the image, applies the SAME deterministic preprocessing as final
     evaluation (EXIF orientation -> RGB -> letterbox to 224x224 -> normalise)
  3. runs inference and prints the predicted class and all class probabilities
  4. if a validation-selected selective threshold (tau) and/or temperature is
     available (checkpoint meta / --summary / results/<experiment>/summary.json),
     applies temperature scaling and abstains when max probability < tau;
     otherwise returns the plain argmax prediction (no abstention)
  5. never needs test labels

Options:
    --summary  results/<exp>/summary.json (default: try to find it from the
               checkpoint's experiment_id under results/)
    --tau      override the threshold (default: from summary)
    --temperature  override temperature (default: from summary or 1.0)
    --device   cpu / cuda (default: cuda if available else cpu)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.dataset import dataset_cfg  # noqa: E402
from src.models import build_model  # noqa: E402
from src.preprocessing import build_inference_transform  # noqa: E402
from src.utils import CLASSES  # noqa: E402


def _load_summary(weights: Path, meta: dict, explicit: str | None):
    if explicit:
        return json.loads(Path(explicit).read_text(encoding="utf-8"))
    exp_id = meta.get("experiment_id")
    if exp_id:
        for cand in (REPO / "results" / exp_id / "summary.json", weights.parent / "eval_summary.json"):
            if cand.exists():
                return json.loads(cand.read_text(encoding="utf-8"))
    return None


def predict(image_path: str, weights: str, summary: str | None = None, tau: float | None = None,
            temperature: float | None = None, device: str | None = None, topk: int = 3) -> dict:
    wpath = Path(weights)
    ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {})
    model_name = meta.get("model_name", "scratch_cnn")
    model_cfg = meta.get("model_cfg") or {}

    # use the dataset config the model was trained with when present in the checkpoint
    dcfg = (meta.get("dataset_cfg") or dataset_cfg())
    dcfg = dict(dcfg)

    build_cfg = dict(model_cfg)
    if model_name.lower().startswith("resnet"):
        build_cfg["pretrained"] = False  # architecture only; weights come from the checkpoint
    model = build_model(model_name, build_cfg)
    model.load_state_dict(ckpt["model"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()

    size = int(dcfg.get("image_size", 224))
    mean = dcfg.get("normalization", {}).get("mean")
    std = dcfg.get("normalization", {}).get("std")
    pad = tuple(dcfg.get("letterbox_pad_color", [0, 0, 0]))
    exif = bool(dcfg.get("exif_orientation", True))
    tf = build_inference_transform(size=size, mean=mean, std=std, pad_color=pad, exif_orientation=exif)
    x = tf(image_path).unsqueeze(0).to(dev)

    with torch.no_grad():
        logits = model(x).cpu().float().numpy()[0]

    summ = _load_summary(wpath, meta, summary)
    t = temperature if temperature is not None else (summ.get("temperature", 1.0) if summ else 1.0)
    z = logits.astype(np.float64) / float(t)
    z = z - z.max()
    p = np.exp(z) / np.exp(z).sum()

    pred_idx = int(p.argmax())
    conf = float(p[pred_idx])

    if tau is None and summ is not None:
        tau = summ.get("selective_threshold")
    accepted = True if tau is None else bool(conf >= float(tau))

    order = np.argsort(-p)[:topk]
    return {
        "image": str(image_path),
        "model": model_name,
        "experiment_id": meta.get("experiment_id"),
        "predicted_class": CLASSES[pred_idx],
        "confidence": conf,
        "temperature": float(t),
        "threshold_tau": (float(tau) if tau is not None else None),
        "accepted": accepted,
        "top_k": [{"class": CLASSES[int(i)], "probability": float(p[i])} for i in order],
        "probabilities": {c: float(p[i]) for i, c in enumerate(CLASSES)},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="One-command shoe classifier demo")
    ap.add_argument("--image", required=True, help="path to a shoe image")
    ap.add_argument("--weights", required=True, help="path to a .pt checkpoint (best.pt)")
    ap.add_argument("--summary", default=None, help="results/<exp>/summary.json (for T and tau)")
    ap.add_argument("--tau", type=float, default=None, help="override selective threshold")
    ap.add_argument("--temperature", type=float, default=None, help="override temperature")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true", help="also print JSON")
    args = ap.parse_args(argv)

    r = predict(args.image, args.weights, summary=args.summary, tau=args.tau,
                temperature=args.temperature, device=args.device)

    print(f"Image:        {r['image']}")
    print(f"Model:        {r['model']} (experiment {r['experiment_id']})")
    print(f"Prediction:   {r['predicted_class']}  (confidence {r['confidence']:.4f})")
    print("Probabilities:")
    for item in r["top_k"]:
        print(f"  {item['class']:<12} {item['probability']:.4f}")
    if r["threshold_tau"] is not None:
        if r["accepted"]:
            print(f"ABSTENTION CHECK: accepted (confidence {r['confidence']:.4f} >= tau {r['threshold_tau']:.4f})")
        else:
            print(f"ABSTAIN: confidence {r['confidence']:.4f} < tau {r['threshold_tau']:.4f} — no reliable prediction")
    else:
        print("ABSTENTION CHECK: no validation-selected threshold available (plain prediction, no abstention)")
    if args.json:
        print(json.dumps(r, indent=2))
    return r


if __name__ == "__main__":
    main()
