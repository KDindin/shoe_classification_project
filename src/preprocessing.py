"""Image preprocessing (plan section 5) — deterministic inference pipeline.

Pipeline for EVERY image (validation, phone test, demo):
  1. open with Pillow
  2. apply EXIF orientation (ImageOps.exif_transpose) so the photo is upright
  3. convert to RGB (3 channels)
  4. aspect-ratio-preserving resize + symmetric padding ("letterbox") to 224x224
       - scale s = min(target_w / w, target_h / h)
       - new_w = ceil(w*s), new_h = ceil(h*s)  (rounded UP so padding is never negative)
       - resize with bilinear interpolation, pad with letterbox_pad_color (black)
         and centre the image
     -> NO centre crop that could cut off the shoe (plan 5.2)
  5. to float tensor, scale to [0, 1]
  6. normalise with the configured mean/std (ImageNet mean/std, see
     configs/dataset.yaml; the same normalisation is used for BOTH models)

Training images: same deterministic letterbox, then the moderate augmentation
defined in configs/dataset.yaml (plan 7.5), and finally the same float
conversion + normalisation.  Validation/test images get NO augmentation.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageOps

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def _pil_input(img) -> Image.Image:
    """Normalise a PIL image / path / array-ish input to an upright RGB PIL image."""
    if isinstance(img, (str, bytes)) or hasattr(img, "__fspath__"):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        # accept numpy arrays / tensors
        img = Image.fromarray(np.asarray(img).astype("uint8"))
    return img


def load_image(path, exif_orientation: bool = True) -> Image.Image:
    """Open an image, apply EXIF orientation, convert to RGB, check it is readable."""
    with Image.open(path) as im:
        im.load()
        if exif_orientation:
            im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def letterbox(
    img: Image.Image,
    size: int = 224,
    pad_color=(0, 0, 0),
    rounding: str = "round-up",
) -> Image.Image:
    """Aspect-ratio-preserving resize + symmetric padding to `size` x `size`.

    Returns a PIL RGB image of exactly size x size.  The image is centred and
    the padding is filled with `pad_color` (black by default).
    """
    if not isinstance(img, Image.Image):
        img = _pil_input(img)
    img = img.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid image size {w}x{h}")

    target = int(size)
    scale = min(target / w, target / h)
    if rounding == "round-up":
        new_w = min(target, int(math.ceil(w * scale)))
        new_h = min(target, int(math.ceil(h * scale)))
    else:
        new_w = min(target, int(round(w * scale)))
        new_h = min(target, int(round(h * scale)))
    new_w = max(new_w, 1)
    new_h = max(new_h, 1)

    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (target, target), tuple(pad_color))
    x = (target - new_w) // 2
    y = (target - new_h) // 2
    canvas.paste(resized, (x, y))
    return canvas


def to_tensor_normalize(img: Image.Image, mean=None, std=None):
    """PIL RGB image -> float32 CHW tensor, scaled to [0,1] and normalised."""
    import torch
    from torchvision import transforms

    mean = mean or DEFAULT_MEAN
    std = std or DEFAULT_STD
    t = transforms.functional.to_tensor(img)  # float32, [0,1], CHW
    t = transforms.functional.normalize(t, mean=mean, std=std)
    return t


class InferenceTransform:
    """Picklable deterministic transform: letterbox -> ToTensor -> Normalize.

    Class (not closure) so DataLoader workers (spawn on Windows, fork on
    Linux) can pickle it.
    """

    def __init__(self, size=224, mean=None, std=None, pad_color=(0, 0, 0),
                 exif_orientation=True, rounding="round-up"):
        self.size = int(size)
        self.mean = list(mean) if mean is not None else list(DEFAULT_MEAN)
        self.std = list(std) if std is not None else list(DEFAULT_STD)
        self.pad_color = tuple(pad_color)
        self.exif_orientation = bool(exif_orientation)
        self.rounding = rounding

    def __call__(self, path_or_image):
        img = load_image(path_or_image, exif_orientation=self.exif_orientation)
        img = letterbox(img, size=self.size, pad_color=self.pad_color, rounding=self.rounding)
        return to_tensor_normalize(img, self.mean, self.std)


class TrainTransform:
    """Picklable train transform: letterbox + moderate augmentation -> tensor.

    Augmentation (configs/dataset.yaml -> train_augmentation):
      - RandomResizedCrop(scale=(0.8,1.0), ratio=(0.9,1.1)) on the letterboxed canvas
      - RandomHorizontalFlip(p=0.5)
      - RandomRotation(+-10 degrees, fill=pad_color)
      - ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
    Validation/test use InferenceTransform only — no augmentation.
    """

    def __init__(self, size=224, mean=None, std=None, pad_color=(0, 0, 0),
                 exif_orientation=True, aug=None, rounding="round-up"):
        self.size = int(size)
        self.mean = list(mean) if mean is not None else list(DEFAULT_MEAN)
        self.std = list(std) if std is not None else list(DEFAULT_STD)
        self.pad_color = tuple(pad_color)
        self.exif_orientation = bool(exif_orientation)
        self.rounding = rounding
        self.aug = aug or {}
        self.ops = self._build_ops() if self.aug else []

    def _build_ops(self):
        from torchvision import transforms as T

        aug = self.aug
        return [
            T.RandomResizedCrop(
                self.size,
                scale=tuple(aug.get("rrc_scale", [0.8, 1.0])),
                ratio=tuple(aug.get("rrc_ratio", [0.9, 1.1])),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))),
            T.RandomRotation(
                degrees=float(aug.get("rotation_deg", 10)),
                interpolation=T.InterpolationMode.BILINEAR,
                fill=tuple(self.pad_color),
            ),
            T.ColorJitter(
                brightness=float(aug.get("brightness", 0.2)),
                contrast=float(aug.get("contrast", 0.2)),
                saturation=float(aug.get("saturation", 0.2)),
                hue=float(aug.get("hue", 0.02)),
            ),
        ]

    def __call__(self, path_or_image):
        img = load_image(path_or_image, exif_orientation=self.exif_orientation)
        img = letterbox(img, size=self.size, pad_color=self.pad_color, rounding=self.rounding)
        for op in self.ops:
            img = op(img)
        return to_tensor_normalize(img, self.mean, self.std)


def build_inference_transform(
    size: int = 224,
    mean=None,
    std=None,
    pad_color=(0, 0, 0),
    exif_orientation: bool = True,
    rounding: str = "round-up",
):
    """Return the deterministic transform used for validation, phone test and the demo."""
    return InferenceTransform(size=size, mean=mean, std=std, pad_color=pad_color,
                              exif_orientation=exif_orientation, rounding=rounding)


def build_train_transform(
    size: int = 224,
    mean=None,
    std=None,
    pad_color=(0, 0, 0),
    exif_orientation: bool = True,
    aug: dict | None = None,
    rounding: str = "round-up",
):
    """Return the training transform (letterbox + moderate augmentation)."""
    return TrainTransform(size=size, mean=mean, std=std, pad_color=pad_color,
                          exif_orientation=exif_orientation, aug=aug, rounding=rounding)
