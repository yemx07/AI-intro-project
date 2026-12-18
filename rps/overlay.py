"""Frames overlays shared by the Streamlit UI, the CLI and the figures.

OpenCV's ``putText`` only renders ASCII, so every string drawn *into* a frame is
English; all Chinese copy lives in the surrounding UI (Streamlit widgets or the
terminal), where fonts are not an issue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .game import RoundPhase, RoundResult
    from .vision import Prediction

FONT = cv2.FONT_HERSHEY_SIMPLEX
BANNER_BG = (18, 18, 24)
ACCENT = (0, 215, 255)
WIN_COLOR = (60, 210, 60)
LOSE_COLOR = (60, 60, 230)
DRAW_COLOR = (0, 200, 255)


def put_text_center(img: np.ndarray, text: str, y: int, scale: float,
                    color: tuple[int, int, int], thickness: int = 3) -> None:
    """Draw ``text`` horizontally centred on ``y`` (baseline)."""
    size = cv2.getTextSize(text, FONT, scale, thickness)[0]
    x = max(0, (img.shape[1] - size[0]) // 2)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def fit_scale(text: str, scale: float, max_width: int,
              thickness: int = 2, minimum: float = 0.4) -> float:
    """Shrink ``scale`` until ``text`` fits into ``max_width`` pixels."""
    while scale > minimum:
        width = cv2.getTextSize(text, FONT, scale, thickness)[0][0]
        if width <= max_width:
            break
        scale -= 0.05
    return scale


def annotate(frame: np.ndarray, phase: "RoundPhase", countdown: int,
             prediction: Optional["Prediction"],
             result: Optional["RoundResult"],
             truth: Optional[str] = None) -> np.ndarray:
    """Burn the game HUD into a BGR frame and return a new array."""
    from .game import Outcome, RoundPhase

    img = frame.copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 40), BANNER_BG, -1)
    cv2.putText(img, "RPS ARENA", (14, 28), FONT, 0.75, ACCENT, 2, cv2.LINE_AA)

    if prediction is not None:
        label = f"{prediction.label.upper()}  {prediction.confidence * 100:.0f}%"
        label_scale = fit_scale(label, 0.65, max(80, w - 190), 2, 0.45)
        size = cv2.getTextSize(label, FONT, label_scale, 2)[0]
        cv2.putText(img, label, (w - size[0] - 14, 28), FONT, label_scale,
                    (240, 240, 240), 2, cv2.LINE_AA)
        if prediction.bbox:
            x, y, bw, bh = prediction.bbox
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (60, 220, 60), 2)

    if truth:
        truth_text = truth.value if hasattr(truth, "value") else str(truth)
        cv2.putText(img, f"truth: {truth_text}", (14, h - 14), FONT, 0.55,
                    (170, 170, 170), 1, cv2.LINE_AA)

    if phase is RoundPhase.COUNTDOWN:
        put_text_center(img, "READY", int(h * 0.30), 1.1, (240, 240, 240), 2)
        put_text_center(img, str(countdown), int(h * 0.62), 4.2, ACCENT, 10)
        put_text_center(img, "Show your hand!", int(h * 0.80), 0.8,
                        (240, 240, 240), 2)
    elif phase is RoundPhase.SHOOT:
        put_text_center(img, "SHOOT!", int(h * 0.55), 2.4, ACCENT, 8)
        put_text_center(img, "Hold the gesture for a moment", int(h * 0.80),
                        0.7, (240, 240, 240), 2)
    elif phase is RoundPhase.RESOLVED and result is not None:
        mapping = {Outcome.WIN: ("YOU WIN", WIN_COLOR),
                   Outcome.LOSE: ("COMPUTER WINS", LOSE_COLOR),
                   Outcome.DRAW: ("DRAW", DRAW_COLOR)}
        text, color = mapping[result.outcome]
        cv2.rectangle(img, (0, h - 92), (w, h), BANNER_BG, -1)
        sub = (f"you {result.player.value.upper()}   "
               f"cpu {result.computer.value.upper()}")
        put_text_center(img, text, h - 40, fit_scale(text, 1.5, w - 40, 5),
                        color, 5)
        put_text_center(img, sub, h - 12, fit_scale(sub, 0.6, w - 40, 2),
                        (220, 220, 220), 2)
    return img