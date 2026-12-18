"""Record webcam pictures per gesture for optional personal fine-tuning.

The public dataset was photographed on a white background; a real room is not.
Collecting a few hundred pictures of *your* camera and then running
``scripts/finetune.py`` is the cheapest way to close that gap.

Usage::

    python scripts/collect_webcam_data.py --label rock --count 200
    python scripts/collect_webcam_data.py --label paper --count 200
    python scripts/collect_webcam_data.py --label scissors --count 200

A window opens; the script captures one picture every ``--interval`` seconds
while a gesture is visible (it skips frames where the skin mask finds nothing).
Press ``q`` to stop early.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import CLASSES, DATA_DIR, ensure_dirs  # noqa: E402
from rps.vision import CameraStream, crop_hand  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, choices=list(CLASSES))
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--interval", type=float, default=0.25,
                        help="seconds between captures")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", default=str(DATA_DIR / "webcam"))
    args = parser.parse_args()

    ensure_dirs()
    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.png")))

    stream = CameraStream(args.index)
    if not stream.ok:
        print(f"无法打开摄像头: {stream.error}")
        return 2
    print(f"录制「{args.label}」手势 → {out_dir}（已有 {existing} 张）")
    print("把整只手掌放进画面，缓慢变换角度/距离；按 q 结束。")

    saved = 0
    last_save = 0.0
    try:
        while saved < args.count:
            frame = stream.read()
            if frame is None:
                time.sleep(0.02)
                continue
            _, bbox = crop_hand(frame)
            overlay = frame.copy()
            status = "hand ok" if bbox is not None else "no hand"
            color = (60, 220, 60) if bbox is not None else (60, 60, 230)
            if bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 40), (20, 20, 26), -1)
            cv2.putText(overlay, f"{args.label.upper()}  {saved}/{args.count}  "
                                 f"{status}  q=quit",
                        (12, 27), FONT, 0.65, color, 2, cv2.LINE_AA)
            cv2.imshow("collect - q to quit", overlay)

            now = time.time()
            if bbox is not None and now - last_save >= args.interval:
                name = out_dir / f"web_{args.label}_{int(now * 1000)}.png"
                cv2.imwrite(str(name), frame)
                saved += 1
                last_save = now

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        stream.stop()

    total = len(list(out_dir.glob("*.png")))
    print(f"本次新增 {saved} 张，累计 {total} 张 → {out_dir}")
    print(f"下一步：python scripts/finetune.py --data {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())