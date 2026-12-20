"""Datasets and CSV loaders for the shoe-classification project.

Training / validation images
    data/train.csv, data/val.csv  columns: rel, source, source_class, project_class, sha256
    The image file is ``<train_image_root>/<rel>`` (on Kaggle: /kaggle/input/<rel>).

Phone test images
    data/test_manifest.csv  columns: image_id, filename, class_name, relative_path, ...
    relative_path is relative to the repository root (labeled_test_set/<class>/<filename>).

This module only lists/loads images — it never modifies the split files.
"""
from __future__ import annotations

import os
from pathlib import Path

from torch.utils.data import Dataset

from .preprocessing import build_inference_transform, build_train_transform
from .utils import LABEL_MAP, REPO_ROOT, read_csv_rows


# ---------------------------------------------------------------------------
# CSV loading helpers
# ---------------------------------------------------------------------------
def load_split_csv(path) -> list:
    """Read train.csv / val.csv -> list of dicts with class index added."""
    rows = read_csv_rows(path)
    out = []
    for r in rows:
        cls = r["project_class"].strip()
        if cls not in LABEL_MAP:
            raise ValueError(f"unknown project_class {cls!r} in {path}")
        out.append(
            {
                "rel": r["rel"].strip(),
                "source": r.get("source", "").strip(),
                "source_class": r.get("source_class", "").strip(),
                "project_class": cls,
                "label": LABEL_MAP[cls],
                "sha256": r.get("sha256", "").strip(),
            }
        )
    return out


def load_test_manifest(path) -> list:
    """Read test_manifest.csv -> list of dicts with class index + image path."""
    rows = read_csv_rows(path)
    out = []
    for r in rows:
        cls = r["class_name"].strip()
        if cls not in LABEL_MAP:
            raise ValueError(f"unknown class_name {cls!r} in {path}")
        out.append(
            {
                "image_id": r["image_id"].strip(),
                "filename": r["filename"].strip(),
                "project_class": cls,
                "label": LABEL_MAP[cls],
                "relative_path": r["relative_path"].strip(),
                "sha256": r.get("sha256", "").strip(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
class ShoeSplitDataset(Dataset):
    """Train/validation dataset built from a split CSV.

    Parameters
    ----------
    rows : list[dict]
        Output of load_split_csv().
    image_root : str | Path
        Prefix of the `rel` paths (Kaggle: /kaggle/input).
    transform : callable
        Takes a file path (str) and returns a float tensor.
    return_meta : bool
        If True, __getitem__ returns (tensor, label, meta_dict).
    """

    def __init__(self, rows, image_root, transform, return_meta: bool = False):
        self.rows = rows
        self.image_root = Path(image_root)
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self):
        return len(self.rows)

    def image_path(self, i) -> Path:
        return self.image_root / self.rows[i]["rel"]

    def __getitem__(self, i):
        row = self.rows[i]
        path = self.image_root / row["rel"]
        x = self.transform(str(path))
        y = int(row["label"])
        if self.return_meta:
            return x, y, {"rel": row["rel"], "project_class": row["project_class"], "label": y}
        return x, y


class PhoneTestDataset(Dataset):
    """Own phone-photo test set, listed in data/test_manifest.csv.

    Paths are relative to the repository root (labeled_test_set/<class>/<file>).
    The deterministic inference transform is used; no augmentation.
    Note: the test set is ONLY used by the final evaluation workflow — it is
    never touched by training/validation/temperature/threshold code.
    """

    def __init__(self, manifest_rows, root=None, transform=None, return_meta: bool = True):
        self.rows = manifest_rows
        self.root = Path(root) if root is not None else REPO_ROOT
        self.transform = transform or build_inference_transform()
        self.return_meta = return_meta

    def __len__(self):
        return len(self.rows)

    def image_path(self, i) -> Path:
        return Path(self.root) / self.rows[i]["relative_path"]

    def __getitem__(self, i):
        row = self.rows[i]
        path = self.image_path(i)
        x = self.transform(str(path))
        y = int(row["label"])
        if self.return_meta:
            return x, y, {
                "image_id": row["image_id"],
                "filename": row["filename"],
                "project_class": row["project_class"],
                "relative_path": row["relative_path"],
                "label": y,
            }
        return x, y


# ---------------------------------------------------------------------------
# Convenience builders (read defaults from configs/dataset.yaml)
# ---------------------------------------------------------------------------
def dataset_cfg(config_path=None) -> dict:
    from .utils import load_yaml, repo_path

    path = config_path or repo_path("configs", "dataset.yaml")
    return load_yaml(path)


def stratified_cap(rows: list, per_class: int, seed: int = 5113) -> list:
    """Deterministic per-class subset of the split rows (for the size-limited runs).

    Keeps at most `per_class` rows of EVERY project class (all rows of a class if
    it has fewer).  Order inside a class is shuffled with `seed`, then the first
    `per_class` rows are kept and the result is sorted back to the original
    file order (so the subset does not depend on dict ordering elsewhere).
    `per_class` None/0 -> all rows returned unchanged.
    """
    import random

    if not per_class:
        return rows
    by_class = {}
    for i, r in enumerate(rows):
        by_class.setdefault(r["project_class"], []).append(i)
    rng = random.Random(seed)
    keep = set()
    for cls in sorted(by_class):
        idx = by_class[cls]
        rng.shuffle(idx)
        keep.update(sorted(idx)[:int(per_class)])
    return [r for i, r in enumerate(rows) if i in keep]


def make_train_val_datasets(cfg: dict, image_root=None):
    """Build (train_ds, val_ds) from the split CSVs and dataset.yaml.

    Train -> deterministic letterbox + moderate augmentation (plan 7.5).
    Val   -> deterministic letterbox only (no augmentation).
    Optional size limits (cfg: max_per_class_train / max_per_class_val, or the
    CLI flags of src.train) take a stratified subset of the SAME split files;
    the split files themselves are never modified.
    """
    image_root = image_root or cfg.get("train_image_root", "/kaggle/input")
    size = int(cfg.get("image_size", 224))
    mean = cfg.get("normalization", {}).get("mean")
    std = cfg.get("normalization", {}).get("std")
    pad = tuple(cfg.get("letterbox_pad_color", [0, 0, 0]))
    exif = bool(cfg.get("exif_orientation", True))
    aug = cfg.get("train_augmentation", {})
    rounding = cfg.get("letterbox_rounding", "round-up")
    seed = int(cfg.get("subset_seed", 5113))

    train_rows = load_split_csv(os.path.join(REPO_ROOT, cfg.get("train_csv", "data/train.csv")))
    val_rows = load_split_csv(os.path.join(REPO_ROOT, cfg.get("val_csv", "data/val.csv")))
    if cfg.get("max_per_class_train"):
        train_rows = stratified_cap(train_rows, int(cfg["max_per_class_train"]), seed=seed)
    if cfg.get("max_per_class_val"):
        val_rows = stratified_cap(val_rows, int(cfg["max_per_class_val"]), seed=seed)

    train_tf = build_train_transform(
        size=size, mean=mean, std=std, pad_color=pad, exif_orientation=exif, aug=aug,
        rounding=rounding,
    )
    val_tf = build_inference_transform(
        size=size, mean=mean, std=std, pad_color=pad, exif_orientation=exif,
        rounding=rounding,
    )
    # validation dataset returns meta too: predict_logits() collects (x, y, meta)
    return ShoeSplitDataset(train_rows, image_root, train_tf), ShoeSplitDataset(
        val_rows, image_root, val_tf, return_meta=True
    )


def make_val_dataset(cfg: dict, image_root=None):
    """Build only the validation dataset (deterministic transform) from data/val.csv."""
    image_root = image_root or cfg.get("train_image_root", "/kaggle/input")
    size = int(cfg.get("image_size", 224))
    mean = cfg.get("normalization", {}).get("mean")
    std = cfg.get("normalization", {}).get("std")
    pad = tuple(cfg.get("letterbox_pad_color", [0, 0, 0]))
    exif = bool(cfg.get("exif_orientation", True))
    rounding = cfg.get("letterbox_rounding", "round-up")
    val_rows = load_split_csv(os.path.join(REPO_ROOT, cfg.get("val_csv", "data/val.csv")))
    if cfg.get("max_per_class_val"):
        val_rows = stratified_cap(val_rows, int(cfg["max_per_class_val"]), seed=int(cfg.get("subset_seed", 5113)))
    val_tf = build_inference_transform(size=size, mean=mean, std=std, pad_color=pad,
                                       exif_orientation=exif, rounding=rounding)
    return ShoeSplitDataset(val_rows, image_root, val_tf, return_meta=True)


def make_phone_test_dataset(cfg: dict, root=None):
    """Build the phone-test dataset from data/test_manifest.csv (deterministic transform)."""
    size = int(cfg.get("image_size", 224))
    mean = cfg.get("normalization", {}).get("mean")
    std = cfg.get("normalization", {}).get("std")
    pad = tuple(cfg.get("letterbox_pad_color", [0, 0, 0]))
    exif = bool(cfg.get("exif_orientation", True))
    rounding = cfg.get("letterbox_rounding", "round-up")
    rows = load_test_manifest(os.path.join(REPO_ROOT, cfg.get("test_manifest_csv", "data/test_manifest.csv")))
    tf = build_inference_transform(size=size, mean=mean, std=std, pad_color=pad,
                                   exif_orientation=exif, rounding=rounding)
    if root is None:
        root = cfg.get("test_root", ".")
    # relative roots are relative to the repository root, never the cwd
    root = Path(root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    return PhoneTestDataset(rows, root=root, transform=tf)
