"""Split construction and transform tests (synthetic folder tree)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import CLASSES, IMG_SIZE  # noqa: E402
from rps.data import (build_transforms, collect_samples, load_split,  # noqa: E402
                      make_splits, write_split)


def make_tree(root: Path, train_per_class: int = 30, test_per_class: int = 6) -> Path:
    """Create ``root/train/<class>/*.png`` and ``root/test/<class>/*.png``."""
    raw = root / "raw"
    for split, count in (("train", train_per_class), ("test", test_per_class)):
        for label in CLASSES:
            folder = raw / split / label
            folder.mkdir(parents=True)
            for index in range(count):
                Image.fromarray(np.full((8, 8, 3), 128, np.uint8)).save(
                    folder / f"{label}{index:03d}.png")
    return raw


class SplitTest(unittest.TestCase):
    def test_collect_samples_labels_every_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = make_tree(Path(tmp))
            samples = collect_samples(raw)
        self.assertEqual(len(samples), 3 * (30 + 6))
        self.assertEqual({label for _, label in samples}, set(CLASSES))

    def test_official_layout_keeps_test_set_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = make_tree(Path(tmp))
            split = make_splits(collect_samples(raw), seed=7)
        counts = split["counts"]
        self.assertEqual(counts["test"], 3 * 6)
        self.assertEqual(counts["val"], 3 * 3)
        self.assertEqual(counts["train"], 3 * 27)
        self.assertTrue(all(p.startswith("test/") for p in
                            [item["path"] for item in split["samples"]["test"]]))

    def test_splits_do_not_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = make_tree(Path(tmp))
            split = make_splits(collect_samples(raw), seed=7)
        sets = {name: {item["path"] for item in split["samples"][name]}
                for name in ("train", "val", "test")}
        self.assertFalse(sets["train"] & sets["val"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["val"] & sets["test"])

    def test_every_class_present_in_each_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = make_tree(Path(tmp))
            split = make_splits(collect_samples(raw), seed=7)
        for name in ("train", "val", "test"):
            labels = {item["label"] for item in split["samples"][name]}
            self.assertEqual(labels, set(CLASSES), f"{name} misses a class")

    def test_split_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = make_tree(Path(tmp))
            samples = collect_samples(raw)
            first = make_splits(samples, seed=11)["samples"]
            second = make_splits(samples, seed=11)["samples"]
        self.assertEqual(first, second)

    def test_write_and_load_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = make_tree(Path(tmp))
            split = make_splits(collect_samples(raw), seed=3)
            path = Path(tmp) / "split.json"
            write_split(split, path)
            loaded = load_split(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["seed"], 3)
        self.assertEqual(loaded["counts"], split["counts"])


class TransformTest(unittest.TestCase):
    def test_eval_transform_outputs_tensor(self) -> None:
        _, eval_tf = build_transforms(IMG_SIZE, augment=False)
        image = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), np.uint8))
        tensor = eval_tf(image)
        self.assertEqual(tuple(tensor.shape), (3, IMG_SIZE, IMG_SIZE))
        self.assertAlmostEqual(float(tensor.mean()), 0.0, delta=1.0)

    def test_augment_transform_is_random(self) -> None:
        train_tf, _ = build_transforms(IMG_SIZE, augment=True)
        image = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), np.uint8))
        first, second = train_tf(image), train_tf(image)
        self.assertFalse(np.allclose(first.numpy(), second.numpy()),
                         "augmentation must actually change the image")


if __name__ == "__main__":
    unittest.main(verbosity=2)