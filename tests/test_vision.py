"""Preprocessing, smoothing and stream tests — synthetic frames only."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import IMG_SIZE  # noqa: E402
from rps.vision import (WHITEN_THRESHOLD, GestureSmoother,  # noqa: E402
                        background_ratio, crop_hand, preprocess_frame,
                        rgb_to_tensor, whiten_background)

SKIN_BGR = (150, 180, 230)      # roughly RGB(230, 180, 150)


def frame_with_blob(x: int = 240, y: int = 140, w: int = 160, h: int = 200
                    ) -> np.ndarray:
    frame = np.full((480, 640, 3), 40, np.uint8)
    cv2.rectangle(frame, (x, y), (x + w, y + h), SKIN_BGR, -1)
    return frame


class PreprocessTest(unittest.TestCase):
    def test_center_mode_shape(self) -> None:
        rgb, used, bbox = preprocess_frame(np.zeros((480, 640, 3), np.uint8),
                                           mode="center")
        self.assertEqual(rgb.shape, (IMG_SIZE, IMG_SIZE, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(used, "center")
        self.assertIsNone(bbox)

    def test_skin_mode_finds_the_hand(self) -> None:
        rgb, used, bbox = preprocess_frame(frame_with_blob(), mode="skin")
        # 深灰背景会被判为“杂乱”，因此自动加一层白底化
        self.assertIn(used, {"skin", "skin_white"})
        self.assertIsNotNone(bbox)
        x, y, w, h = bbox
        self.assertAlmostEqual(x, 240, delta=12)
        self.assertAlmostEqual(y, 140, delta=12)
        self.assertGreater(w, 100)
        self.assertGreater(h, 140)
        self.assertEqual(rgb.shape, (IMG_SIZE, IMG_SIZE, 3))

    def test_white_background_stays_untouched(self) -> None:
        frame = np.full((480, 640, 3), 255, np.uint8)
        cv2.rectangle(frame, (240, 140), (400, 340), SKIN_BGR, -1)
        _, used, _ = preprocess_frame(frame, mode="skin")
        self.assertEqual(used, "skin", "白底图片不应触发白底化")

    def test_background_ratio_discriminates_clutter(self) -> None:
        clean = np.full((300, 300, 3), 255, np.uint8)
        cv2.rectangle(clean, (80, 80), (220, 220), SKIN_BGR, -1)
        clutter = np.full((300, 300, 3), 60, np.uint8)
        cv2.rectangle(clutter, (80, 80), (220, 220), SKIN_BGR, -1)
        self.assertLess(background_ratio(clean), WHITEN_THRESHOLD)
        self.assertGreater(background_ratio(clutter), WHITEN_THRESHOLD)

    def test_whiten_background_removes_clutter(self) -> None:
        clutter = np.full((120, 120, 3), 40, np.uint8)
        cv2.rectangle(clutter, (30, 30), (90, 90), SKIN_BGR, -1)
        whitened = whiten_background(clutter)
        self.assertEqual(background_ratio(whitened), 0.0)
        self.assertGreater(float(whitened.mean()), float(clutter.mean()))

    def test_skin_mode_falls_back_without_skin(self) -> None:
        plain = np.full((480, 640, 3), 30, np.uint8)
        _, used, bbox = preprocess_frame(plain, mode="skin")
        self.assertEqual(used, "center", "no skin pixels must degrade to center crop")
        self.assertIsNone(bbox)

    def test_crop_hand_ignores_tiny_blobs(self) -> None:
        crop, bbox = crop_hand(frame_with_blob(0, 0, 8, 8))
        self.assertIsNone(crop)
        self.assertIsNone(bbox)

    def test_tensor_normalisation(self) -> None:
        rgb = np.full((IMG_SIZE, IMG_SIZE, 3), 255, np.uint8)
        tensor = rgb_to_tensor(rgb)
        self.assertEqual(tuple(tensor.shape), (1, 3, IMG_SIZE, IMG_SIZE))
        self.assertTrue(np.allclose(tensor.numpy()[0, :, 0, 0],
                                    (1.0 - np.array([0.485, 0.456, 0.406]))
                                    / np.array([0.229, 0.224, 0.225]), atol=1e-5))


class SmootherTest(unittest.TestCase):
    def test_needs_enough_agreeing_frames(self) -> None:
        smoother = GestureSmoother(window=7, min_votes=5, min_confidence=0.5)
        for _ in range(4):
            self.assertIsNone(smoother.update("rock", 0.9))
        self.assertEqual(smoother.update("rock", 0.9), "rock")

    def test_low_confidence_never_locks(self) -> None:
        smoother = GestureSmoother(window=7, min_votes=3, min_confidence=0.6)
        for _ in range(6):
            self.assertIsNone(smoother.update("paper", 0.4))

    def test_flicker_is_averaged_out(self) -> None:
        smoother = GestureSmoother(window=7, min_votes=5, min_confidence=0.5)
        votes = ["rock", "rock", "rock", "rock", "paper", "rock", "rock"]
        results = [smoother.update(label, 0.9) for label in votes]
        self.assertEqual(results[-1], "rock")

    def test_reset_clears_buffer(self) -> None:
        smoother = GestureSmoother(window=5, min_votes=3, min_confidence=0.5)
        for _ in range(5):
            smoother.update("scissors", 0.9)
        self.assertEqual(smoother.majority()[0], "scissors")
        smoother.reset()
        self.assertIsNone(smoother.majority())


if __name__ == "__main__":
    unittest.main(verbosity=2)