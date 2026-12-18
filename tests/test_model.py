"""Model, checkpoint and metric tests — CPU only, a few seconds."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import CLASSES, IMG_SIZE  # noqa: E402
from rps.models import (build_model, count_parameters, load_checkpoint,  # noqa: E402
                        save_checkpoint)
from rps.train import compute_metrics  # noqa: E402


class ModelTest(unittest.TestCase):
    def test_every_architecture_forward(self) -> None:
        batch = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        for arch in ("smallcnn", "deepcnn", "mobilenet_v3_small"):
            with self.subTest(arch=arch):
                model = build_model(arch, num_classes=len(CLASSES),
                                    pretrained=False).eval()
                with torch.no_grad():
                    logits = model(batch)
                self.assertEqual(tuple(logits.shape), (2, len(CLASSES)))
                self.assertGreater(count_parameters(model), 10_000)

    def test_parameter_budget_is_cpu_friendly(self) -> None:
        model = build_model("smallcnn", num_classes=3)
        self.assertLess(count_parameters(model), 1_500_000,
                        "SmallCNN must stay small enough for realtime CPU use")

    def test_invalid_arch(self) -> None:
        with self.assertRaises(ValueError):
            build_model("transformer", num_classes=3)

    def test_checkpoint_roundtrip(self) -> None:
        model = build_model("smallcnn", num_classes=len(CLASSES))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            save_checkpoint(path, model, arch="smallcnn", classes=CLASSES,
                            img_size=IMG_SIZE, metrics={"accuracy": 0.99},
                            extra={"note": "unit-test"})
            self.assertTrue(path.exists())
            restored, meta = load_checkpoint(path, "cpu")
            self.assertEqual(meta["arch"], "smallcnn")
            self.assertEqual(tuple(meta["classes"]), CLASSES)
            self.assertEqual(meta["img_size"], IMG_SIZE)
            self.assertAlmostEqual(meta["metrics"]["accuracy"], 0.99)

            probe = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
            model.eval()
            restored.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(probe), restored(probe),
                                               atol=1e-5))


class MetricsTest(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        targets = np.array([0, 1, 2, 0, 1, 2])
        metrics = compute_metrics(targets, targets.copy())
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["confusion_matrix"],
                         [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        self.assertEqual(metrics["n_samples"], 6)

    def test_all_wrong_predictions(self) -> None:
        targets = np.array([0, 0, 1, 1, 2, 2])
        preds = np.array([1, 1, 2, 2, 0, 0])
        metrics = compute_metrics(targets, preds)
        self.assertAlmostEqual(metrics["accuracy"], 0.0)
        self.assertAlmostEqual(metrics["macro_f1"], 0.0)
        for name in CLASSES:
            self.assertEqual(metrics["per_class"][name]["recall"], 0.0)

    def test_confusion_matrix_shape_follows_classes(self) -> None:
        metrics = compute_metrics(np.array([0, 1, 2]), np.array([0, 1, 2]))
        self.assertEqual(len(metrics["confusion_matrix"]), len(CLASSES))
        self.assertEqual(metrics["classes"], list(CLASSES))


if __name__ == "__main__":
    unittest.main(verbosity=2)