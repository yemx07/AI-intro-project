"""Rebuild every report figure from the artefacts saved by training.

Nothing here trains or evaluates a network: it reads ``results/metrics_*.json``
and ``models/best_model.pt`` and re-renders

* ``results/figures/confusion_<name>.png``  – per-configuration confusion matrix
* ``results/figures/curves_<name>.png``     – per-configuration loss/accuracy curves
* ``results/figures/comparison.png``        – accuracy / macro-F1 / latency bars
* ``docs/demo.png``                         – three real test images with the HUD

Usage::

    python scripts/make_report_figures.py
    python scripts/make_report_figures.py --skip-demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import (CLASSES, DEFAULT_CHECKPOINT, FIG_DIR,  # noqa: E402
                        MODEL_DIR, RAW_DIR, RESULTS_DIR)
from rps.game import Move, RoundResult, judge  # noqa: E402
from rps.overlay import annotate, put_text_center  # noqa: E402
from rps.plotting import setup_matplotlib  # noqa: E402
from rps.train import plot_confusion, plot_curves  # noqa: E402

plt = setup_matplotlib()

NAME_ZH = {"baseline": "基线 CNN", "aug": "数据增强", "deep": "更深网络",
           "transfer": "ImageNet 迁移"}
CONFIG_ORDER = ("baseline", "aug", "deep", "transfer")


def load_metrics() -> list[dict]:
    files = sorted(RESULTS_DIR.glob("metrics_*.json"))
    out = []
    for path in files:
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            print(f"skip unreadable {path.name}")
    return out


def history_of(metrics: dict) -> Optional[dict]:
    """Curve data lives in the metrics JSON; older runs kept it only in the
    checkpoint's ``extra`` block, so fall back to that."""
    if metrics.get("history"):
        return metrics["history"]
    checkpoint = MODEL_DIR / f"rps_{metrics['config']['name']}.pt"
    if not checkpoint.exists():
        return None
    try:
        import torch

        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except Exception:                          # noqa: BLE001 - optional extra
        return None
    return (blob.get("extra") or {}).get("history")


def rebuild_single(metrics: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for m in metrics:
        name = m["config"]["name"]
        plot_confusion(m["confusion_matrix"], CLASSES,
                       f"{name} (test acc={m['accuracy']:.3f})",
                       FIG_DIR / f"confusion_{name}.png")
        history = history_of(m)
        if history:
            plot_curves(history, name, FIG_DIR / f"curves_{name}.png")
            print(f"  confusion_{name}.png  curves_{name}.png")
        else:
            print(f"  confusion_{name}.png  (curve data missing)")


def rebuild_comparison(metrics: list[dict]) -> None:
    """Grouped bar chart: accuracy, macro-F1 (left axis), latency (right axis)."""
    order = {name: i for i, name in enumerate(CONFIG_ORDER)}
    metrics = sorted(metrics, key=lambda m: order.get(m["config"]["name"], 99))
    names = [NAME_ZH.get(m["config"]["name"], m["config"]["name"]) for m in metrics]
    acc = [m["accuracy"] * 100 for m in metrics]
    f1 = [m["macro_f1"] * 100 for m in metrics]
    lat = [m["latency"]["mean_ms"] for m in metrics]

    x = np.arange(len(names))
    width = 0.28
    fig, ax = plt.subplots(figsize=(9.4, 4.8), dpi=150)
    b1 = ax.bar(x - width, acc, width, label="测试准确率 (%)", color="#3b6ea5")
    b2 = ax.bar(x, f1, width, label="宏平均 F1 (%)", color="#5aa469")
    ax.set_ylim(0, 108)
    ax.set_ylabel("百分比 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("四组配置在 RPS 测试集上的表现")
    for bars in (b1, b2):
        for rect in bars:
            ax.annotate(f"{rect.get_height():.1f}",
                        (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        ha="center", va="bottom", fontsize=8)

    ax2 = ax.twinx()
    b3 = ax2.bar(x + width, lat, width, label="单帧延迟 (ms)", color="#c46a3a")
    ax2.set_ylabel("单帧延迟 (ms)")
    for rect in b3:
        ax2.annotate(f"{rect.get_height():.1f}",
                     (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                     ha="center", va="bottom", fontsize=8)

    handles = [b1, b2, b3]
    ax.legend(handles, [h.get_label() for h in handles],
              loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    out = FIG_DIR / "comparison.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.relative_to(ROOT)}")


def _square(image: np.ndarray, size: int = 380) -> np.ndarray:
    h, w = image.shape[:2]
    scale = size / max(h, w)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 24, np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def _letterbox(image: np.ndarray, width: int = 640,
               height: int = 480) -> np.ndarray:
    """Fit an arbitrary image onto a standard 640x480 dark canvas."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 18, np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def _pick_frame(predictor, candidates: list[Path], label: str,
                tries: int = 15) -> np.ndarray:
    """Prefer a test image the model actually gets right for the showcase."""
    fallback = None
    for path in candidates[:tries]:
        frame = _letterbox(cv2.imread(str(path)))
        fallback = frame if fallback is None else fallback
        if predictor.predict(frame, mode="skin").label == label:
            return frame
    return fallback if fallback is not None else _letterbox(
        cv2.imread(str(candidates[0])))


def build_demo() -> None:
    """docs/demo.png – three real test images, HUD burned in, side by side."""
    if not DEFAULT_CHECKPOINT.exists():
        print("  demo skipped: models/best_model.pt not found")
        return
    from rps.game import RoundResult, judge
    from rps.vision import Predictor

    predictor = Predictor(DEFAULT_CHECKPOINT)
    panels: list[np.ndarray] = []
    for cls in CLASSES:
        candidates = sorted((RAW_DIR / "test" / cls).glob("*.png"))
        if not candidates:
            print(f"  demo skipped: no test images for {cls}")
            return
        frame = _pick_frame(predictor, candidates, cls)
        prediction = predictor.predict(frame, mode="skin")
        player = Move.from_label(prediction.label)
        computer = Move.SCISSORS if player is not Move.SCISSORS else Move.ROCK
        outcome = judge(player, computer)
        result = RoundResult(index=1, player=player, computer=computer,
                             outcome=outcome, player_score=1, computer_score=0,
                             confidence=prediction.confidence)
        print(f"  demo {cls:8s} -> {prediction.label:8s} "
              f"conf={prediction.confidence:.2f}")
        patch = annotate(frame, _resolved_phase(), 0, prediction, result,
                         truth=cls)
        panels.append(_square(patch))

    gutter = 10
    width = panels[0].shape[1] * len(panels) + gutter * (len(panels) - 1)
    body = np.full((panels[0].shape[0], width, 3), 24, np.uint8)
    for i, panel in enumerate(panels):
        x = i * (panel.shape[1] + gutter)
        body[:, x:x + panel.shape[1]] = panel

    header = np.full((64, width, 3), 18, np.uint8)
    put_text_center(header, "RPS ARENA - CNN gesture recognition", 42, 0.95,
                    (0, 215, 255), 2)
    footer = np.full((34, width, 3), 18, np.uint8)
    put_text_center(footer, "three test images -> ROCK / PAPER / SCISSORS",
                    23, 0.55, (210, 210, 210), 1)

    demo = np.vstack([header, body, footer])
    out = ROOT / "docs" / "demo.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), demo)
    print(f"  {out.relative_to(ROOT)}  ({demo.shape[1]}x{demo.shape[0]})")


def _resolved_phase():
    from rps.game import RoundPhase
    return RoundPhase.RESOLVED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-demo", action="store_true",
                        help="do not rebuild docs/demo.png")
    args = parser.parse_args()

    metrics = load_metrics()
    if not metrics:
        raise SystemExit("results/metrics_*.json 不存在，请先运行训练脚本")
    print(f"loaded {len(metrics)} result file(s)")
    print("per-configuration figures:")
    rebuild_single(metrics)
    print("comparison figure:")
    rebuild_comparison(metrics)
    if not args.skip_demo:
        print("demo image:")
        build_demo()
    print("done")


if __name__ == "__main__":
    main()