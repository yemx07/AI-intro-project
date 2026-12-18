"""Headless smoke test for the Streamlit UI.

Runs the real ``app/streamlit_app.py`` through ``streamlit.testing.v1.AppTest``
with the demo-image source (no camera, no browser), clicks "开始新对局" and
drives a few reruns until the first round is recorded.

Usage::

    python scripts/smoke_ui.py            # one round
    python scripts/smoke_ui.py --rounds 3 # up to a whole match

Exit code 0 means the page rendered without exceptions and at least one round
was played; anything else prints the Streamlit exception for debugging.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("RPS_DEMO_SOURCE", "1")   # never touch the webcam


def find_button(at, text: str):
    for button in at.button:
        if text in (button.label or ""):
            return button
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1,
                        help="stop once the match has this many rounds")
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"),
                           default_timeout=args.timeout)
    at.run()
    if at.exception:
        print("RENDER FAILED:")
        for exc in at.exception:
            print(" -", exc.value)
        return 1
    print(f"render ok: {len(at.button)} buttons, {len(at.markdown)} markdown blocks")

    start = find_button(at, "开始新对局")
    if start is None:
        print("FAILED: '开始新对局' button not found")
        return 1
    start.click()
    at.run()
    if at.exception:
        print("CLICK FAILED:", at.exception[0].value)
        return 1

    match = at.session_state["match"]
    deadline = time.time() + args.timeout
    iterations = 0
    while time.time() < deadline:
        match = at.session_state["match"]
        if len(match.rounds) >= args.rounds or match.finished:
            break
        time.sleep(0.6)
        at.run()
        iterations += 1
        if at.exception:
            print("RUNTIME FAILED:", at.exception[0].value)
            return 1
    print(f"reruns driven: {iterations}")

    match = at.session_state["match"]
    print(f"rounds recorded: {len(match.rounds)}  score "
          f"{match.player_score}:{match.computer_score}  finished={match.finished}")
    for r in match.rounds[-3:]:
        print(f"  round {r.index}: you={r.player.value:<8} cpu={r.computer.value:<8} "
              f"{r.outcome.value}  conf={r.confidence:.2f}")
    if not match.rounds:
        print("FAILED: no round was recorded")
        return 1
    print("smoke test OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())