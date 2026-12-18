"""Command-line end-to-end game — the acceptance test without a browser.

Two ways to play:

* **camera**  ``python scripts/play_cli.py`` opens the webcam in an OpenCV
  window.  A round starts with a 3-2-1 countdown, then the model has a few
  seconds to lock a stable gesture.
* **images**  ``python scripts/play_cli.py --images data/raw/test --rounds 6``
  replays the whole match against dataset pictures, so the rules, the scoring
  and the model can be checked on a machine without a webcam.

Both paths share :class:`rps.game.Match` and :class:`rps.game.RoundFlow`, so the
CLI proves the same logic the Streamlit UI uses.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import CLASS_ZH, DEFAULT_CHECKPOINT, RESULTS_DIR, ensure_dirs
from rps.game import Match, Move, Outcome, RoundFlow, RoundPhase
from rps.vision import (CameraStream, GestureSmoother, ImageFolderStream,
                        Predictor, list_camera_indexes)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _center_text(img, text, y, scale, color, thickness):
    size = cv2.getTextSize(text, FONT, scale, thickness)[0]
    x = max(0, (img.shape[1] - size[0]) // 2)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, phase: RoundPhase, countdown: int,
             prediction, match: Optional[Match], last: Optional[str]) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 34), (20, 20, 26), -1)
    score = f"{match.player_score} : {match.computer_score}" if match else "0 : 0"
    cv2.putText(img, f"YOU {score} CPU", (12, 24), FONT, 0.7, (240, 240, 240),
                2, cv2.LINE_AA)
    if prediction is not None:
        text = f"{prediction.label.upper()} {prediction.confidence:.0%}"
        cv2.putText(img, text, (w - 180, 24), FONT, 0.65, (0, 220, 255), 2,
                    cv2.LINE_AA)
    if phase is RoundPhase.COUNTDOWN:
        _center_text(img, str(countdown), int(h * 0.6), 4.0, (0, 220, 255), 10)
        _center_text(img, "READY", int(h * 0.28), 1.0, (240, 240, 240), 2)
    elif phase is RoundPhase.SHOOT:
        _center_text(img, "SHOOT!", int(h * 0.55), 2.2, (0, 215, 255), 7)
    elif phase is RoundPhase.RESOLVED and last:
        _center_text(img, last, h - 30, 0.9, (60, 220, 60), 3)
    return img


def describe(result) -> str:
    return (f"{result.player.zh} vs {result.computer.zh} → {result.outcome.zh}"
            f"  (比分 {result.player_score}:{result.computer_score})")


def print_round(result) -> None:
    print(f"  你的手势 : {result.player.zh:<3} ({result.confidence:.1%} 置信度)")
    print(f"  电脑出拳 : {result.computer.zh}")
    print(f"  判定     : {result.outcome.zh}")
    print(f"  比分     : 你 {result.player_score} : {result.computer_score} 电脑")


def play(source_type: str, source, predictor: Predictor, match: Match,
         *, mode: str, votes: int, window: int, confidence: float,
         show_window: bool, pick_label: Optional[str] = None,
         deck: Optional[list[Path]] = None, fps_cap: float = 30.0) -> dict:
    """Run one match to completion and return a machine-readable report."""
    smoother = GestureSmoother(window=window, min_votes=votes,
                               min_confidence=confidence)
    flow = RoundFlow(countdown_s=3.0, shoot_s=5.0)
    last_text: Optional[str] = None
    latencies: list[float] = []
    current_image: Optional[np.ndarray] = None

    def next_image() -> np.ndarray:
        pool = [p for p in (deck or []) if pick_label in (None, "random",
                                                          p.parent.name)]
        path = random.choice(pool or deck or [])
        image = cv2.imread(str(path))
        return cv2.resize(image, (640, 480))

    # fresh round helper ---------------------------------------------------
    def start_round() -> None:
        nonlocal smoother, last_text, current_image
        smoother = GestureSmoother(window=window, min_votes=votes,
                                   min_confidence=confidence)
        flow.start()
        last_text = None
        if source_type == "images":
            current_image = next_image()
        print(f"\n=== 第 {match.rounds_played + 1} 回合 "
              f"(已进行 {match.rounds_played} 回合) ===")

    print(f"\n对局开始：{match.best_of} 局 {match.target_wins} 胜制")
    start_round()

    while not match.finished:
        frame_bgr = current_image if source_type == "images" else source.read()
        if frame_bgr is None:
            print("  画面读取失败，重试…")
            time.sleep(0.05)
            continue
        now = time.monotonic()
        phase = flow.phase(now)

        prediction = None
        if phase in (RoundPhase.SHOOT, RoundPhase.RESOLVED):
            prediction = predictor.predict(frame_bgr, mode=mode)
            latencies.append(prediction.latency_ms)

        if phase is RoundPhase.SHOOT:
            locked = smoother.update(prediction.label, prediction.confidence)
            if locked:
                result = match.play_round(Move.from_label(locked),
                                          prediction.confidence)
                print_round(result)
                last_text = f"{result.outcome.zh}  {result.player.zh} vs {result.computer.zh}"
                flow.resolve(now)
                phase = RoundPhase.RESOLVED
                if not match.finished:
                    time.sleep(1.4)
                    start_round()
                    continue
        elif phase is RoundPhase.RESOLVED:
            since = now - (flow.resolved_at
                           if flow.resolved_at is not None
                           else flow.started_at + flow.countdown_s + flow.shoot_s)
            if since > 2.0:
                if not match.finished:
                    print("  （超时未识别到稳定手势，本回合重试）")
                    start_round()
                    continue

        if show_window:
            canvas = draw_hud(frame_bgr, phase,
                              0 if phase is not RoundPhase.COUNTDOWN
                              else flow.countdown_number(now),
                              prediction, match, last_text)
            cv2.imshow("RPS - q to quit", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                start_round()
        else:
            time.sleep(1.0 / fps_cap)

    if show_window:
        cv2.destroyAllWindows()

    report = {
        "best_of": match.best_of,
        "finished": match.finished,
        "winner": match.winner,
        "score": {"player": match.player_score,
                  "computer": match.computer_score},
        "rounds": [r.to_row() for r in match.rounds],
        "source": source_type,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
        "frames": len(latencies),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--camera", type=int, default=None,
                        help="camera index; omitting it with --images uses images")
    parser.add_argument("--images", default=None,
                        help="folder of pictures to play against (no webcam needed)")
    parser.add_argument("--gesture", default="random",
                        choices=["random", "rock", "paper", "scissors"],
                        help="force the demo pictures to one class")
    parser.add_argument("--rounds", type=int, default=5,
                        help="best-of N (3/5/7)")
    parser.add_argument("--mode", default="skin", choices=["skin", "center"])
    parser.add_argument("--votes", type=int, default=5)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--json-out", default=None,
                        help="write the match report as JSON")
    args = parser.parse_args()

    ensure_dirs()
    if args.list_cameras:
        print("可用摄像头序号:", list_camera_indexes())
        return 0

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = (ROOT / checkpoint).resolve()
    if not checkpoint.exists():
        print(f"模型不存在: {checkpoint}\n请先运行 scripts/train_all.py")
        return 2

    predictor = Predictor(checkpoint)
    print(f"模型: {checkpoint.name}  arch={predictor.meta.get('arch')}  "
          f"img={predictor.img_size}px  线程={torch_threads()}")

    match = Match(best_of=args.rounds, seed=args.seed)
    deck = None
    if args.images:
        folder = Path(args.images)
        if not folder.is_absolute():
            folder = (ROOT / folder).resolve()
        deck = sorted(folder.glob("**/*.png"))
        if not deck:
            print(f"{folder} 中没有 png 图片")
            return 2
        random.Random(args.seed).shuffle(deck)
        print(f"演示图片: {len(deck)} 张 (来自 {folder})")
        report = play("images", None, predictor, match, mode=args.mode,
                      votes=args.votes, window=args.window,
                      confidence=args.confidence, show_window=False,
                      pick_label=args.gesture, deck=deck)
    else:
        index = args.camera if args.camera is not None else 0
        stream = CameraStream(index)
        if not stream.ok:
            print(f"无法打开摄像头 {index}: {stream.error}")
            print("可以改用演示模式: python scripts/play_cli.py --images data/raw/test")
            return 3
        print("摄像头已打开。窗口内按 q 退出，空格重开本回合。")
        report = play("camera", stream, predictor, match, mode=args.mode,
                      votes=args.votes, window=args.window,
                      confidence=args.confidence, show_window=True)
        stream.stop()

    print("\n" + "=" * 46)
    for row in report["rounds"]:
        print(f"  #{row['回合']}  {row['你']:<3} vs {row['电脑']:<3}  "
              f"{row['结果']:<4} {row['比分']}")
    print("=" * 46)
    winner_text = {"player": "你赢了整局！", "computer": "电脑赢了整局",
                   "tie": "平局"}.get(report["winner"], "对局未结束")
    print(f"最终比分 你 {report['score']['player']} : "
          f"{report['score']['computer']} 电脑 —— {winner_text}")
    if report["mean_latency_ms"] is not None:
        print(f"单帧平均推理耗时 {report['mean_latency_ms']} ms "
              f"({report['frames']} 帧)")

    out = args.json_out or str(RESULTS_DIR / "cli_match_report.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"报告已写入 {out}")
    return 0


def torch_threads() -> int:
    import torch

    return torch.get_num_threads()


if __name__ == "__main__":
    raise SystemExit(main())