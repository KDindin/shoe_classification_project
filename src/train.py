"""Training script — DSSC5113 Final Project (Phase 3).

Trains one model (scratch CNN or ResNet-18) with one seed on the fixed
train/val split and saves everything that belongs to the run:

  experiments/<experiment_id>/config.json         full config + env record
  experiments/<experiment_id>/env.json            environment + pip freeze
  experiments/<experiment_id>/history.json        per-epoch train/val loss + metrics
  experiments/<experiment_id>/metrics_val.json    final validation metrics (best epoch)
  experiments/<experiment_id>/val_predictions.csv val logits/probs/predictions (best ckpt)
  experiments/<experiment_id>/best.pt             best checkpoint (weights, NOT committed)
  experiments/<experiment_id>/last.pt             last-epoch checkpoint (not committed)

and appends one row to experiments/experiment_log.csv (also for failed runs).

Usage (Kaggle notebook, after adding both datasets via + Add Input):
    !python -m src.train --config configs/scratch_cnn.yaml --experiment-id E01 --seed 42
    !python -m src.train --config configs/resnet18.yaml    --experiment-id E04 --seed 42

The phone-test set is NOT touched by this script (evaluation is separate,
src/evaluate.py, run once after all training is finished).
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# allow `python src/train.py` as well as `python -m src.train`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .dataset import dataset_cfg, make_train_val_datasets
from .inference import logits_to_prob, predict_logits, probs_to_predictions, prediction_rows
from .models import (
    build_model,
    count_parameters,
    set_backbone_trainable_resnet18,
)
from .utils import (
    CLASSES,
    classification_metrics,
    collect_env,
    ensure_dir,
    load_yaml,
    repo_path,
    set_seed,
    write_json,
)

LOG_CSV = repo_path("experiments", "experiment_log.csv")
LOG_FIELDS = [
    "experiment_id", "date", "model", "seed", "dataset_version", "split_version",
    "image_size", "batch_size", "learning_rate", "optimizer", "weight_decay",
    "loss", "augmentation", "epochs", "best_epoch", "train_loss", "val_loss",
    "val_accuracy", "val_macro_f1", "training_time", "gpu", "checkpoint",
    "status", "notes",
]


def append_experiment_log(row: dict) -> None:
    """Append one row to experiments/experiment_log.csv (header created if missing)."""
    ensure_dir(LOG_CSV.parent)
    exists = LOG_CSV.exists() and LOG_CSV.stat().st_size > 0
    with open(LOG_CSV, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def _accuracy(logits, y):
    return float((np.asarray(logits).argmax(axis=1) == np.asarray(y)).mean()) if len(y) else 0.0


def _macro_f1_from_logits(logits, y):
    from .utils import macro_f1

    return macro_f1(np.asarray(y), np.asarray(logits).argmax(axis=1))


class EarlyStopping:
    """Validation-based early stopping on the monitored metric (higher is better)."""

    def __init__(self, monitor="val_macro_f1", patience=7, min_delta=0.0005):
        self.monitor = monitor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = -float("inf")
        self.best_epoch = -1
        self.bad_epochs = 0

    def update(self, value: float, epoch: int) -> tuple:
        """Returns (improved, should_stop)."""
        if value > self.best + self.min_delta:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience


def evaluate_val(model, val_ds, device, batch_size=64, num_workers=4):
    """Run the model over validation data -> (logits, labels, meta, loss-like stats)."""
    logits, meta = predict_logits(model, val_ds, batch_size=batch_size, device=device, num_workers=num_workers)
    y = np.array([int(m["label"]) for m in meta], dtype=int)
    return logits, y, meta


def build_optimizer(model, optimizer_name: str, lr: float, weight_decay: float):
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    name = optimizer_name.lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {optimizer_name!r}")


def _run_epoch_train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(x)
        n += len(x)
    return total_loss / max(n, 1)


def _make_loss(loss_fn_kind: str, label_smoothing: float = 0.0, class_weights=None):
    import torch.nn as nn

    kind = (loss_fn_kind or "cross_entropy").lower()
    if kind == "weighted_cross_entropy":
        w = None
        if class_weights is not None:
            import torch

            w = torch.tensor(class_weights, dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def train_one(
    cfg: dict,
    experiment_id: str,
    seed: int,
    out_dir: Path,
    image_root: str | None = None,
    dataset_config: str | None = None,
):
    """Train a single run (scratch CNN or ResNet-18, including the two-stage ResNet flow)."""
    import torch
    from torch.utils.data import DataLoader

    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    dcfg = dataset_cfg(dataset_config)
    # size-limited runs: stratified caps on the SAME split files (cfg["data_limit"])
    for k in ("max_per_class_train", "max_per_class_val"):
        if cfg.get("data_limit", {}).get(k):
            dcfg[k] = int(cfg["data_limit"][k])
    model_name = cfg.get("model", cfg.get("model_name", "scratch_cnn"))
    if not (out_dir / "config.json").exists():
        write_json(out_dir / "config.json", {
            "experiment_id": experiment_id, "seed": seed, "config": cfg, "env": {},
        })
    deterministic = bool(cfg.get("deterministic", True))
    set_seed(seed, deterministic=deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_root = image_root or dcfg.get("train_image_root", "/kaggle/input")
    num_workers = int(cfg.get("num_workers", 4))
    pin_memory = bool(cfg.get("pin_memory", True)) and device.type == "cuda"

    train_ds, val_ds = make_train_val_datasets(dcfg, image_root=image_root)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("empty train or validation dataset — check train.csv/val.csv and train_image_root")

    # dataloader generator seeded for reproducibility of the shuffling/augmentation order
    gen = torch.Generator()
    gen.manual_seed(seed)

    # ------------------------------------------------------------------
    # Model + stages: scratch CNN = 1 stage, ResNet-18 = frozen + finetune
    # ------------------------------------------------------------------
    model = build_model(model_name, cfg).to(device)
    is_resnet = model_name.lower().startswith("resnet")
    if is_resnet:
        stages = cfg.get("stages") or {}
        stage_list = [
            ("frozen", stages.get("frozen", {"epochs": 5, "learning_rate": 1e-3, "weight_decay": 1e-4, "optimizer": "adamw", "batch_size": 32})),
            ("finetune", stages.get("finetune", {"epochs": 20, "learning_rate": 1e-4, "weight_decay": 1e-4, "optimizer": "adamw", "batch_size": 32})),
        ]
    else:
        stage_list = [
            (
                "train",
                {
                    "epochs": int(cfg.get("epochs", 30)),
                    "learning_rate": float(cfg.get("learning_rate", 1e-3)),
                    "weight_decay": float(cfg.get("weight_decay", 1e-4)),
                    "optimizer": cfg.get("optimizer", "adamw"),
                    "batch_size": int(cfg.get("batch_size", 32)),
                },
            )
        ]

    early_cfg = cfg.get("early_stopping", {}) or {}
    es = EarlyStopping(
        monitor=early_cfg.get("monitor", "val_macro_f1"),
        patience=int(early_cfg.get("patience", 7)),
        min_delta=float(early_cfg.get("min_delta", 0.0005)),
    )
    loss_kind = cfg.get("loss", "cross_entropy")
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    criterion = _make_loss(loss_kind, label_smoothing, cfg.get("class_weights"))

    history = []
    global_epoch = 0
    best = {"epoch": -1, "stage": None, "val_macro_f1": -1.0, "state_dict": None,
            "val_logits": None, "val_labels": None, "val_meta": None, "val_loss": None}
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    optimizer = None
    train_loader = None

    t_start = time.time()
    for stage_name, stage in stage_list:
        stage_epochs = int(stage.get("epochs", 0))
        if stage_epochs <= 0:
            continue
        bs = int(stage.get("batch_size", cfg.get("batch_size", 32)))
        train_loader = DataLoader(
            train_ds, batch_size=bs, shuffle=True, num_workers=num_workers,
            pin_memory=pin_memory, generator=gen, drop_last=False,
        )
        if is_resnet:
            trainable = stage_name != "frozen"
            set_backbone_trainable_resnet18(model, trainable)
        else:
            for p in model.parameters():
                p.requires_grad = True

        optimizer = build_optimizer(model, stage.get("optimizer", "adamw"),
                                    float(stage.get("learning_rate", 1e-3)),
                                    float(stage.get("weight_decay", 1e-4)))

        for _ in range(stage_epochs):
            global_epoch += 1
            t_ep = time.time()
            train_loss = _run_epoch_train(model, train_loader, optimizer, criterion, device)

            logits_val, y_val, meta_val = evaluate_val(model, val_ds, device,
                                                       batch_size=bs, num_workers=num_workers)
            # validation loss with the same criterion (auxiliary)
            with torch.no_grad():
                tl = torch.from_numpy(logits_val.astype(np.float32))
                yl = torch.from_numpy(y_val.astype(np.int64))
                val_loss = float(criterion(tl, yl).item())

            val_acc = _accuracy(logits_val, y_val)
            val_f1 = _macro_f1_from_logits(logits_val, y_val)

            improved, should_stop = es.update(val_f1, global_epoch)
            rec = {
                "epoch": global_epoch,
                "stage": stage_name,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
                "val_macro_f1": float(val_f1),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_time_s": round(time.time() - t_ep, 2),
                "improved": bool(improved),
            }
            history.append(rec)
            print(
                f"[{experiment_id}] epoch {global_epoch:3d} ({stage_name}) "
                f"train_loss {train_loss:.4f} val_loss {val_loss:.4f} "
                f"val_acc {val_acc:.4f} val_macro_f1 {val_f1:.4f} "
                f"{'*' if improved else ''} {rec['epoch_time_s']}s",
                flush=True,
            )

            if improved:
                best.update({
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "val_macro_f1": float(val_f1),
                    "val_accuracy": float(val_acc),
                    "val_loss": float(val_loss),
                    "train_loss": float(train_loss),
                    "state_dict": copy.deepcopy(model.state_dict()),
                    "val_logits": logits_val.copy(),
                    "val_labels": y_val.copy(),
                    "val_meta": meta_val,
                })
                torch.save(
                    {
                        "model": model.state_dict(),
                        "meta": {
                            "model_name": model_name,
                            "seed": seed,
                            "experiment_id": experiment_id,
                            "epoch": global_epoch,
                            "stage": stage_name,
                            "val_macro_f1": float(val_f1),
                            "val_accuracy": float(val_acc),
                            "classes": CLASSES,
                            "model_cfg": cfg,
                            "dataset_cfg": dcfg,
                        },
                    },
                    best_path,
                )

            if should_stop:
                print(f"[{experiment_id}] early stopping at epoch {global_epoch} "
                      f"(best val_macro_f1 {es.best:.4f} at epoch {es.best_epoch})", flush=True)
                break
        if should_stop:
            break

    training_time = time.time() - t_start

    # last checkpoint
    torch.save(
        {
            "model": model.state_dict(),
            "meta": {"model_name": model_name, "seed": seed, "experiment_id": experiment_id,
                     "epoch": global_epoch, "classes": CLASSES},
        },
        last_path,
    )

    if best["state_dict"] is None:
        raise RuntimeError("no evaluation happened during training")

    # reload best state -> final validation predictions with the best checkpoint
    model.load_state_dict(best["state_dict"])
    logits_val, y_val, meta_val = evaluate_val(model, val_ds, device, batch_size=64, num_workers=num_workers)
    probs = logits_to_prob(logits_val)
    pred, conf = probs_to_predictions(probs)
    metrics = classification_metrics(y_val, pred)
    metrics.update({
        "val_loss": float(best["val_loss"]),
        "train_loss": float(best["train_loss"]),
        "best_epoch": int(best["epoch"]),
        "best_stage": best["stage"],
        "checkpoint": str(best_path),
        "num_train": int(len(train_ds)),
        "num_val": int(len(val_ds)),
        "data_limit": cfg.get("data_limit"),
    })

    # save validation predictions (plan: saved validation predictions, CSV/JSON)
    ensure_dir(out_dir)
    rows = prediction_rows(meta_val, probs, model_name=model_name, seed=seed, temperature=1.0)
    for r, lg in zip(rows, logits_val):
        for c, cname in enumerate(CLASSES):
            r[f"logit_{cname}"] = f"{float(lg[c]):.6f}"
    _write_val_rows(out_dir / "val_predictions.csv", rows)

    write_json(out_dir / "metrics_val.json", metrics)
    write_json(out_dir / "history.json", history)

    return {
        "model": model_name,
        "seed": seed,
        "best_epoch": int(best["epoch"]),
        "best_stage": best["stage"],
        "val_macro_f1": float(metrics["macro_f1"]),
        "val_accuracy": float(metrics["accuracy"]),
        "val_loss": float(best["val_loss"]),
        "train_loss": float(best["train_loss"]),
        "training_time": round(training_time, 2),
        "epochs_run": global_epoch,
        "num_train": int(len(train_ds)),
        "num_val": int(len(val_ds)),
        "checkpoint": str(best_path),
        "params": count_parameters(model),
    }


def _write_val_rows(path, rows):
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one model/seed run (DSSC5113)")
    ap.add_argument("--config", required=True, help="configs/scratch_cnn.yaml or configs/resnet18.yaml")
    ap.add_argument("--experiment-id", required=True, help="e.g. E01")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--train-root", default=None, help="image root for the rel paths (default: /kaggle/input)")
    ap.add_argument("--out-root", default=None, help="output root (default: experiments/)")
    ap.add_argument("--no-log", action="store_true", help="do not append to experiment_log.csv")
    ap.add_argument("--change", default=None, help="for additional experiments: what changed vs the baseline")
    ap.add_argument("--set", nargs="*", default=None,
                    help="config overrides for additional experiments, e.g. --set learning_rate=0.002 loss=weighted_cross_entropy")
    ap.add_argument("--max-per-class-train", type=int, default=None,
                    help="stratified cap per class on the train split (subset of data/train.csv; 0/None = full)")
    ap.add_argument("--max-per-class-val", type=int, default=None,
                    help="stratified cap per class on the validation split (subset of data/val.csv; 0/None = full)")
    ap.add_argument("--dataset-config", default=None,
                    help="dataset config yaml (default configs/dataset.yaml; e.g. configs/dataset_v2.yaml for experiment 2)")
    args = ap.parse_args(argv)

    dataset_config = args.dataset_config
    if dataset_config and not Path(dataset_config).is_absolute():
        dataset_config = str(repo_path(dataset_config))

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = repo_path(args.config)
    cfg = load_yaml(cfg_path)
    # --set key=value overrides (numbers/bools parsed).  Dotted keys reach
    # nested config entries, e.g. --set stages.frozen.epochs=1 stages.finetune.epochs=1
    for kv in (args.set or []):
        k, _, v = kv.partition("=")
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                if v.lower() in ("true", "false"):
                    v = v.lower() == "true"
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = v
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    cfg["experiment_id"] = args.experiment_id
    cfg["seed"] = seed

    # optional size-limited runs (stratified subset of the SAME split files)
    if args.max_per_class_train is not None or args.max_per_class_val is not None:
        cfg["data_limit"] = {
            "max_per_class_train": int(args.max_per_class_train or 0),
            "max_per_class_val": int(args.max_per_class_val or 0),
        }

    out_root = Path(args.out_root) if args.out_root else repo_path("experiments")
    out_dir = ensure_dir(out_root / args.experiment_id)

    env = collect_env()
    write_json(out_dir / "env.json", env)
    write_json(out_dir / "config.json", {
        "experiment_id": args.experiment_id,
        "seed": seed,
        "config_path": str(cfg_path),
        "dataset_config_path": dataset_config or str(repo_path("configs", "dataset.yaml")),
        "config": cfg,
        "change": args.change,
        "env": {k: v for k, v in env.items() if k != "pip_freeze"},
    })

    dcfg = dataset_cfg(dataset_config)
    model_name = cfg.get("model", "")
    log_row = {
        "experiment_id": args.experiment_id,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "seed": seed,
        "dataset_version": dcfg.get("dataset_version", "public-v1"),
        "split_version": dcfg.get("split_version", "split-seed5113"),
        "image_size": dcfg.get("image_size", 224),
        "batch_size": cfg.get("batch_size", cfg.get("stages", {}).get("finetune", {}).get("batch_size", "")),
        "learning_rate": cfg.get("learning_rate", cfg.get("stages", {}).get("finetune", {}).get("learning_rate", "")),
        "optimizer": cfg.get("optimizer", cfg.get("stages", {}).get("finetune", {}).get("optimizer", "")),
        "weight_decay": cfg.get("weight_decay", cfg.get("stages", {}).get("finetune", {}).get("weight_decay", "")),
        "loss": cfg.get("loss", "cross_entropy"),
        "augmentation": dcfg.get("train_augmentation", {}).get("name", ""),
        "epochs": cfg.get("epochs", ""),
        "gpu": env.get("gpu", ""),
        "notes": cfg.get("notes", ""),
    }
    if args.change:
        log_row["notes"] = (str(log_row["notes"]) + " | change: " + args.change).strip(" |")
    if cfg.get("data_limit"):
        dl = cfg["data_limit"]
        log_row["notes"] = (
            str(log_row["notes"]) + f" | data_limit: train<={dl.get('max_per_class_train')}/class, "
            f"val<={dl.get('max_per_class_val')}/class"
        ).strip(" |")

    status = "ok"
    log_row["status"] = "running"   # overwritten below; never left empty in the log
    try:
        res = train_one(cfg, args.experiment_id, seed, out_dir, image_root=args.train_root,
                        dataset_config=dataset_config)
        log_row.update({
            "best_epoch": res["best_epoch"],
            "train_loss": f"{res['train_loss']:.4f}",
            "val_loss": f"{res['val_loss']:.4f}",
            "val_accuracy": f"{res['val_accuracy']:.4f}",
            "val_macro_f1": f"{res['val_macro_f1']:.4f}",
            "training_time": res["training_time"],
            "checkpoint": res["checkpoint"],
            "status": status,
        })
        if model_name.lower().startswith("resnet"):
            log_row["epochs"] = f"{cfg.get('stages', {}).get('frozen', {}).get('epochs', 0)}+{cfg.get('stages', {}).get('finetune', {}).get('epochs', 0)} (ran {res['epochs_run']})"
        print(json_dumps(res), flush=True)
    except KeyboardInterrupt:
        log_row["status"] = "interrupted"
        log_row["notes"] = (str(log_row.get("notes", "")) + " | interrupted (KeyboardInterrupt)").strip(" |")
        raise
    except Exception as e:
        status = "failed"
        log_row.update({"status": status, "notes": (str(log_row.get("notes", "")) + f" | error: {e}").strip(" |")})
        write_json(out_dir / "error.json", {"error": str(e), "traceback": traceback.format_exc()})
        traceback.print_exc()
        raise
    finally:
        if not args.no_log:
            append_experiment_log(log_row)


def json_dumps(obj):
    import json

    return json.dumps(obj, indent=2, default=str)


if __name__ == "__main__":
    main()
