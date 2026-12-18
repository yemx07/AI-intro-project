"""Camera I/O, frame preprocessing, inference and temporal smoothing.

Two preprocessing modes exist because the public dataset and a webcam look
very different:

* ``center`` — take a square crop around the middle of the frame.  Nothing
  clever, but it never fails.
* ``skin``   — segment the hand with a YCrCb skin-colour mask, crop its
  bounding box and place it on a *white* canvas, which reproduces the
  dataset's "hand on white background" look.  This removes most of the
  background-domain gap at inference time.  It falls back to ``center`` when
  the mask is empty (bad lighting, no hand, weird background).

Both paths end in the same normalisation used for evaluation, so training
and inference stay consistent.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from .config import (CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE,
                     DEFAULT_CHECKPOINT)
from .models import load_checkpoint

# --------------------------------------------------------------- streams ----
class FrameSource:
    """Common interface for anything that yields BGR frames."""

    def read(self) -> Optional[np.ndarray]:  # pragma: no cover - interface
        raise NotImplementedError

    def stop(self) -> None:  # pragma: no cover - interface
        pass

    @property
    def ok(self) -> bool:  # pragma: no cover - interface
        return True


class CameraStream(FrameSource):
    """Background-thread webcam reader that never blocks the UI.

    Grabbing frames in a thread keeps the Streamlit rerun loop snappy: the UI
    always reads the newest frame instead of waiting for ``cv2.read()``.
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 mirror: bool = True) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.mirror = mirror
        self.error: Optional[str] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="camera-stream")

        # CAP_DSHOW opens much faster on Windows; CAP_ANY elsewhere.
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            self.error = f"无法打开摄像头 index={index}"
            self._running = False
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._thread.start()

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 60:
                    self.error = "摄像头连续读取失败"
                    self._running = False
                time.sleep(0.05)
                continue
            failures = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame
            time.sleep(0.005)

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    @property
    def ok(self) -> bool:
        return self._running and self.error is None

    def stop(self) -> None:
        self._running = False
        try:
            self._cap.release()
        except Exception:  # pragma: no cover - defensive
            pass


class ImageFolderStream(FrameSource):
    """Cycle through a folder of images — the "no camera" demo source."""

    def __init__(self, root: Path, pattern: str = "**/*.png",
                 mirror: bool = False, hold: float = 0.12,
                 loop: bool = True) -> None:
        self.files = sorted(Path(root).glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"no images matching {pattern} in {root}")
        self.index = 0
        self.mirror = mirror
        self.hold = hold
        self.loop = loop
        self._last = 0.0
        self._cached: Optional[np.ndarray] = None

    def read(self) -> Optional[np.ndarray]:
        now = time.monotonic()
        if self._cached is not None and now - self._last < self.hold:
            return self._cached.copy()
        if self.index >= len(self.files):
            if not self.loop:
                return None
            self.index = 0
        frame = cv2.imread(str(self.files[self.index]))
        self.index += 1
        if frame is None:
            return None
        if frame.shape[0] != 480 or frame.shape[1] != 640:
            frame = cv2.resize(frame, (640, 480))
        if self.mirror:
            frame = cv2.flip(frame, 1)
        self._cached = frame
        self._last = now
        return frame.copy()


class VideoFileStream(FrameSource):
    """Play an ``.mp4`` file at (roughly) its native frame rate."""

    def __init__(self, path: Path, mirror: bool = False,
                 loop: bool = True) -> None:
        self.path = str(path)
        self.mirror = mirror
        self.loop = loop
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            if not self.loop:
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
        return cv2.flip(frame, 1) if self.mirror else frame

    def stop(self) -> None:
        self._cap.release()


# ---------------------------------------------------------- preprocessing ----
def _skin_mask(frame_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 133, 77], np.uint8),
                       np.array([255, 173, 127], np.uint8))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


#: 背景"杂乱度"阈值：干净白底图约 0.004，真实房间通常 > 0.1。
WHITEN_THRESHOLD = 0.05


def background_ratio(frame_bgr: np.ndarray) -> float:
    """非肤色、也非近白色的像素占比，用来判断背景是否杂乱。

    训练集是白底，所以干净样本接近 0；真实摄像头画面通常在 0.2~0.8，
    两者区分度很高（实测 p90 干净 = 0.007，杂乱 p10 = 0.133）。
    """
    skin = _skin_mask(frame_bgr)
    white = cv2.inRange(frame_bgr, np.array([200, 200, 200], np.uint8),
                        np.array([255, 255, 255], np.uint8))
    clutter = cv2.bitwise_and(cv2.bitwise_not(skin), cv2.bitwise_not(white))
    return float(np.count_nonzero(clutter)) / clutter.size


def whiten_background(frame_bgr: np.ndarray) -> np.ndarray:
    """把手以外的像素刷成白色，模拟训练集的"白底手势"。

    离线实验：杂乱背景下准确率从 47.8% 提升到 68.9%，白底图片不受影响
    （因为只有 ``background_ratio`` 超阈值时才调用）。
    """
    mask = _skin_mask(frame_bgr)
    out = frame_bgr.copy()
    out[mask == 0] = 255
    return out


def crop_hand(frame_bgr: np.ndarray, pad: float = 0.12
              ) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
    """Best skin blob -> square white canvas crop.

    Colour alone cannot tell a hand from a face, so blobs are scored by area
    *and* vertical position: people bring the hand towards the camera (lower or
    central in the frame) while the face usually sits in the upper part.  A
    single blob is simply the largest one.

    Returns ``(crop_bgr, bbox_xywh)``; ``(None, None)`` when no plausible hand
    is found.
    """
    mask = _skin_mask(frame_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    h, w = frame_bgr.shape[:2]

    def blob_score(contour) -> float:
        area = cv2.contourArea(contour)
        _, y, _, bh = cv2.boundingRect(contour)
        cy_norm = (y + bh / 2.0) / max(1, h)
        return area * (0.45 + 0.55 * cy_norm)

    contour = max(contours, key=blob_score)
    area = cv2.contourArea(contour)
    if area < 0.015 * h * w:            # too small to be a hand
        return None, None

    x, y, bw, bh = cv2.boundingRect(contour)
    side = int(max(bw, bh) * (1 + 2 * pad))
    side = max(side, 32)
    cx, cy = x + bw // 2, y + bh // 2
    x0, y0 = cx - side // 2, cy - side // 2
    x1, y1 = cx + side // 2, cy + side // 2

    canvas = np.full((side, side, 3), 255, np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return None, None
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame_bgr[sy0:sy1, sx0:sx1]
    return canvas, (x, y, bw, bh)


def preprocess_frame(frame_bgr: np.ndarray, mode: str = "skin",
                     img_size: int = IMG_SIZE,
                     allow_whiten: bool = True
                     ) -> tuple[np.ndarray, str, Optional[tuple[int, int, int, int]]]:
    """Turn a webcam frame into the model's 96x96 input.

    ``allow_whiten`` 控制"背景杂乱时把手以外像素刷白"这一步：老权重需要它，
    背景增强微调过的权重不需要（开关由 :class:`Predictor` 按权重元数据决定）。

    Returns ``(rgb_96, used_mode, bbox)`` where ``used_mode`` records which
    path actually ran (``skin`` may silently degrade to ``center``).
    """
    bbox = None
    used = mode
    crop = None
    if mode == "skin":
        crop, bbox = crop_hand(frame_bgr)
        if crop is None:
            used = "center"
        elif allow_whiten and background_ratio(crop) > WHITEN_THRESHOLD:
            # 背景不白（真实房间），把手以外的像素刷白，向训练分布靠拢。
            crop = whiten_background(crop)
            used = "skin_white"

    if crop is None:
        h, w = frame_bgr.shape[:2]
        side = min(h, w)
        crop = frame_bgr[(h - side) // 2:(h + side) // 2,
                         (w - side) // 2:(w + side) // 2]

    rgb = cv2.cvtColor(cv2.resize(crop, (img_size, img_size),
                                  interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB)
    return rgb, used, bbox


def rgb_to_tensor(rgb: np.ndarray, img_size: int = IMG_SIZE) -> torch.Tensor:
    """``uint8 HxWx3`` -> normalised ``1x3xHxW`` float tensor."""
    array = rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    if tensor.shape[-1] != img_size:
        tensor = torch.nn.functional.interpolate(
            tensor, size=(img_size, img_size), mode="bilinear",
            align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tensor - mean) / std


# ------------------------------------------------------------- inference ----
@dataclass
class Prediction:
    label: str
    confidence: float
    probs: np.ndarray
    latency_ms: float
    used_mode: str
    bbox: Optional[tuple[int, int, int, int]] = None
    input_rgb: Optional[np.ndarray] = None

    @property
    def move_zh(self) -> str:
        return {"rock": "石头", "paper": "布", "scissors": "剪刀"}[self.label]


class Predictor:
    """Loads a checkpoint once and predicts on single frames."""

    def __init__(self, checkpoint: Optional[Path] = None,
                 device: str = "cpu", threads: Optional[int] = None) -> None:
        self.checkpoint_path = Path(checkpoint or DEFAULT_CHECKPOINT)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"模型文件不存在: {self.checkpoint_path}\n"
                "请先运行 `python scripts/train_all.py --final` 或在 README 中"
                "下载预训练权重。"
            )
        if threads:
            torch.set_num_threads(int(threads))
        self.device = torch.device(device)
        self.model, self.meta = load_checkpoint(self.checkpoint_path, self.device)
        self.classes = tuple(self.meta.get("classes", CLASSES))
        self.img_size = int(self.meta.get("img_size", IMG_SIZE))
        # 用背景增强微调过的权重本身就能抗杂乱背景，白底化反而掉点（0.77 vs 0.79），
        # 所以只对旧权重做自动白底化。
        extra = self.meta.get("extra") or {}
        self.bg_robust = bool(extra.get("bg_robust", False))

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray, mode: str = "skin") -> Prediction:
        rgb, used, bbox = preprocess_frame(frame_bgr, mode=mode,
                                           img_size=self.img_size,
                                           allow_whiten=not self.bg_robust)
        tensor = rgb_to_tensor(rgb, self.img_size).to(self.device)
        start = time.perf_counter()
        logits = self.model(tensor)
        latency = (time.perf_counter() - start) * 1000.0
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        index = int(probs.argmax())
        return Prediction(
            label=self.classes[index],
            confidence=float(probs[index]),
            probs=probs,
            latency_ms=latency,
            used_mode=used,
            bbox=bbox,
            input_rgb=rgb,
        )


class GestureSmoother:
    """Majority vote over a sliding window.

    A webcam prediction flickers; requiring ``min_votes`` agreeing frames
    (with a minimum mean confidence) turns that into a stable "gesture
    locked" signal the game can act on.
    """

    def __init__(self, window: int = 7, min_votes: int = 5,
                 min_confidence: float = 0.55) -> None:
        self.window = window
        self.min_votes = min_votes
        self.min_confidence = min_confidence
        self._buffer: list[tuple[str, float]] = []

    def reset(self) -> None:
        self._buffer.clear()

    def update(self, label: str, confidence: float) -> Optional[str]:
        """Add a frame prediction and return the stable label if any."""
        self._buffer.append((label, float(confidence)))
        if len(self._buffer) > self.window:
            self._buffer.pop(0)
        counts: dict[str, list[float]] = {}
        for name, conf in self._buffer:
            counts.setdefault(name, []).append(conf)
        best = max(counts, key=lambda k: (len(counts[k]), sum(counts[k])))
        votes = len(counts[best])
        mean_conf = sum(counts[best]) / votes
        if votes >= self.min_votes and mean_conf >= self.min_confidence:
            return best
        return None

    def majority(self) -> Optional[tuple[str, float]]:
        """Winner of the current buffer without the confirmation threshold."""
        if not self._buffer:
            return None
        counts: dict[str, list[float]] = {}
        for name, conf in self._buffer:
            counts.setdefault(name, []).append(conf)
        best = max(counts, key=lambda k: len(counts[k]))
        return best, sum(counts[best]) / len(counts[best])


def list_camera_indexes(max_index: int = 5) -> list[int]:
    """Probe a few indexes; used by the CLI to pick a working camera."""
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(index)
        cap.release()
    return found