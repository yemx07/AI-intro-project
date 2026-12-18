"""Dataset discovery, reproducible splits and image transforms.

The public dataset (``rps.zip``) ships as three folders of images, one per
class, with no train/validation/test split.  We therefore build our own
*stratified* split once, write it to ``data/splits/split_seed42.json`` and
re-use that file everywhere (training, evaluation, report).  Committing the
split file makes the experiment reproducible even if the folder listing order
changes on another machine.

If a dataset variant already contains ``train/`` and ``test/`` folders we
respect that boundary and only carve a validation set out of ``train``.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import (CLASS_TO_IDX, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE,
                     SEED, SPLIT_DIR)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}

# Folder names that map onto our three labels.  The public dataset uses the
# plain names, but other mirrors use the numeric TFDS labels.
_LABEL_ALIASES = {
    "rock": {"rock", "rocks", "stone", "0"},
    "paper": {"paper", "papers", "5", "1"},
    "scissors": {"scissors", "scissor", "2"},
}
_ALIAS_TO_LABEL = {alias: label for label, aliases in _LABEL_ALIASES.items()
                   for alias in aliases}


# ----------------------------------------------------------------- scan -----
def collect_samples(raw_dir: Path) -> list[tuple[str, str]]:
    """Walk ``raw_dir`` and return ``[(relative_path, label), ...]``.

    A file belongs to a class when *any* of its parent folders (at most the
    two closest ones) is a known class name.  Keeping only the two closest
    parents avoids surprises when the dataset is nested as
    ``rps/rps/rock/xxx.png``.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"dataset directory {raw_dir} does not exist; run "
            f"`python scripts/download_data.py` first"
        )

    samples: list[tuple[str, str]] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = None
        for parent in list(path.parents)[:2]:
            key = parent.name.strip().lower()
            if key in _ALIAS_TO_LABEL:
                label = _ALIAS_TO_LABEL[key]
                break
        if label is None:
            continue
        samples.append((path.relative_to(raw_dir).as_posix(), label))

    if not samples:
        raise RuntimeError(
            f"no labelled images found under {raw_dir}; expected folders "
            f"named {sorted(_ALIAS_TO_LABEL)}"
        )
    return samples


def _official_tag(rel_path: str) -> str | None:
    parts = [p.lower() for p in Path(rel_path).parts[:-1]]
    if any(p in {"test", "testing", "val", "valid", "validation"} for p in parts):
        return "test"
    if any(p in {"train", "training"} for p in parts):
        return "train"
    return None


def make_splits(samples: Sequence[tuple[str, str]], *, seed: int = SEED,
                val_frac: float = 0.1, test_frac: float = 0.1) -> dict:
    """Build a stratified, leak-free split.

    Returns ``{"train": [...], "val": [...], "test": [...]}`` where every
    entry is ``{"path": rel_path, "label": label}``.
    """
    by_label: dict[str, list[str]] = defaultdict(list)
    for rel_path, label in samples:
        by_label[label].append(rel_path)

    rng = random.Random(seed)
    train, val, test = [], [], []
    tags = {rel: _official_tag(rel) for rel, _ in samples}
    has_official = all(tag is not None for tag in tags.values())

    for label in sorted(by_label):
        paths = sorted(by_label[label])
        rng.shuffle(paths)
        if has_official:
            official_train = [p for p in paths if tags[p] == "train"]
            official_test = [p for p in paths if tags[p] != "train"]
            n_val = max(1, round(len(official_train) * val_frac))
            n_val = min(n_val, len(official_train) - 1)
            val.extend({"path": p, "label": label} for p in official_train[:n_val])
            train.extend({"path": p, "label": label}
                         for p in official_train[n_val:])
            test.extend({"path": p, "label": label} for p in official_test)
        else:
            n_test = max(1, round(len(paths) * test_frac))
            n_val = max(1, round(len(paths) * val_frac))
            test.extend({"path": p, "label": label} for p in paths[:n_test])
            val.extend({"path": p, "label": label}
                       for p in paths[n_test:n_test + n_val])
            train.extend({"path": p, "label": label}
                         for p in paths[n_test + n_val:])

    # Deterministic ordering regardless of dict iteration order.
    for part in (train, val, test):
        part.sort(key=lambda item: item["path"])

    split = {
        "seed": seed,
        "strategy": ("official split + validation carve-out"
                     if has_official else "stratified 80/10/10"),
        "counts": {k: len(v) for k, v in
                   (("train", train), ("val", val), ("test", test))},
        "per_class": {
            name: {
                "train": sum(1 for s in train if s["label"] == name),
                "val": sum(1 for s in val if s["label"] == name),
                "test": sum(1 for s in test if s["label"] == name),
            } for name in sorted(by_label)
        },
        "samples": {"train": train, "val": val, "test": test},
    }
    return split


def write_split(split: dict, path: Path | None = None) -> Path:
    path = Path(path or SPLIT_DIR / "split_seed42.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_split(path: Path | None = None) -> dict:
    path = Path(path or SPLIT_DIR / "split_seed42.json")
    if not path.exists():
        raise FileNotFoundError(
            f"split file {path} not found; run `python scripts/download_data.py`"
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------ transforms ----
def build_transforms(img_size: int = IMG_SIZE, augment: bool = True,
                     strong: bool = False):
    """Return ``(train_transform, eval_transform)``.

    ``eval`` is intentionally minimal (resize to a square) so that the exact
    same normalisation can be reproduced for webcam frames in
    :mod:`rps.vision`.

    Note on horizontal flips: mirroring a hand does not change which of the
    three gestures it shows (a mirrored right-hand "scissors" is a valid
    left-hand scissors), so ``RandomHorizontalFlip`` is a safe augmentation.
    """
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])
    if not augment:
        return eval_tf, eval_tf

    scale = (0.55, 1.0) if strong else (0.7, 1.0)
    ops = [
        transforms.RandomResizedCrop(img_size, scale=scale, ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20, fill=255),
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                               saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        normalize,
    ]
    if strong:
        ops.insert(3, transforms.RandomApply(
            [transforms.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.3))
    train_tf = transforms.Compose(ops)
    return train_tf, eval_tf


class ListImageDataset(Dataset):
    """A dataset backed by an explicit list of ``(path, label)`` pairs."""

    def __init__(self, root: Path, items: Iterable[dict],
                 transform=None) -> None:
        self.root = Path(root)
        self.items = list(items)
        self.transform = transform
        self.labels = [CLASS_TO_IDX[item["label"]] for item in self.items]

    def __len__(self) -> int:  # noqa: D105
        return len(self.items)

    def __getitem__(self, index: int):  # noqa: D105
        item = self.items[index]
        image = Image.open(self.root / item["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def class_distribution(items: Sequence[dict]) -> dict[str, int]:
    """Counts per label, handy for logging the split."""
    return dict(Counter(item["label"] for item in items))


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool,
                num_workers: int = 0, seed: int = SEED):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=False, generator=generator,
        drop_last=False,
    )