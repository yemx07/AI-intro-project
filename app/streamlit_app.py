"""Streamlit front-end: rock-paper-scissors against the computer with webcam.

Run from the repository root::

    streamlit run app/streamlit_app.py

The app is a thin layer on top of :mod:`rps.vision` (camera + inference) and
:mod:`rps.game` (rules + match bookkeeping).  All game state lives in
``st.session_state``; every rerun renders exactly one frame, which gives the
"live video" feel without any JavaScript.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st

# 这个文件必须由 `streamlit run` 启动。直接 `python app/streamlit_app.py` 只会
# 刷一屏 "missing ScriptRunContext" 警告然后退出，所以这里提前给出明确提示。
if not st.runtime.exists():  # pragma: no cover - 仅在误用时触发
    print(
        "这是 Streamlit 应用，不能直接用 python 运行。请在仓库根目录执行：\n"
        "\n"
        "    streamlit run app/streamlit_app.py\n"
        "    python -m streamlit run app/streamlit_app.py        # 同上，等价写法\n"
        "\n"
        "Windows 也可以直接双击/运行 start.bat：\n"
        '    .\\start.bat "C:\\Users\\你\\anaconda3\\envs\\AI-intro\\python.exe"\n',
        file=sys.stderr,
    )
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import (CLASS_ZH, CLASSES, DEFAULT_CHECKPOINT,  # noqa: E402
                        MODEL_DIR, RAW_DIR, ensure_dirs)
from rps.game import (Match, Move, Outcome, RoundFlow, RoundPhase,  # noqa: E402
                      RoundResult)
from rps.overlay import annotate, bgr_to_rgb  # noqa: E402
from rps.vision import (CameraStream, GestureSmoother, Predictor,  # noqa: E402
                        list_camera_indexes)

RESULT_HOLD_S = 2.6          # how long the result banner stays before the next round
COUNTDOWN_S = 3.0            # "3 - 2 - 1 - shoot"
SHOOT_S = 4.5                # recognition window after the countdown
DEMO_DIR = RAW_DIR / "test"  # dataset images used by the no-camera demo mode

# Headless / camera-less environments (CI, remote sandbox) can start directly in
# demo-image mode:  PowerShell  $env:RPS_DEMO_SOURCE = "1"
DEFAULT_SOURCE = "演示图片集" if os.environ.get("RPS_DEMO_SOURCE") else "摄像头"


# --------------------------------------------------------------- page setup --
st.set_page_config(page_title="石头剪刀布 · 摄像头手势对战", page_icon="✊",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 1.2rem;}
      div[data-testid="stMetricValue"] {font-size: 1.6rem;}
      .rps-banner {padding: .55rem .9rem; border-radius: .55rem; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------ demo pictures --
class DemoDeck:
    """Holds one dataset image at a time — the "no webcam" player stand-in."""

    def __init__(self, root: Path) -> None:
        self.files = sorted(Path(root).glob("**/*.png"))
        if not self.files:
            raise FileNotFoundError(f"演示图片目录为空: {root}")
        self.current: Optional[np.ndarray] = None
        self.truth: Optional[str] = None

    def draw(self, label: Optional[str] = None) -> Optional[np.ndarray]:
        pool = [f for f in self.files if label is None or f.parent.name == label]
        pick = random.choice(pool or self.files)
        image = cv2.imread(str(pick))
        if image is None:
            return None
        if image.shape[:2] != (480, 640):
            image = cv2.resize(image, (640, 480))
        self.current = image
        self.truth = pick.parent.name
        return image.copy()

    def read(self) -> Optional[np.ndarray]:
        return None if self.current is None else self.current.copy()

    def stop(self) -> None:  # interface parity with the camera stream
        pass


# ------------------------------------------------------------------ helpers --
def state() -> st.session_state:
    return st.session_state


def init_state() -> None:
    defaults = {
        "match": None,
        "flow": RoundFlow(countdown_s=COUNTDOWN_S, shoot_s=SHOOT_S),
        "last_result": None,
        "awaiting": False,
        "notice": None,
        "stream": None,
        "stream_key": None,
        "predictor": None,
        "predictor_key": None,
        "smoother": None,
        "celebrated": False,
        "deck": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_predictor(checkpoint: Path) -> Predictor:
    # 把修改时间也放进 key：换了权重文件（或重新训练覆盖同名文件）后，
    # 刷新页面就会自动重新加载，不需要手动点「重新加载模型」。
    try:
        stamp = checkpoint.stat().st_mtime
    except OSError:
        stamp = 0.0
    key = (str(checkpoint.resolve()), stamp)
    if st.session_state.predictor_key != key or st.session_state.predictor is None:
        with st.spinner("加载模型…"):
            st.session_state.predictor = Predictor(checkpoint)
        st.session_state.predictor_key = key
    return st.session_state.predictor


def get_smoother(window: int, votes: int, confidence: float) -> GestureSmoother:
    """One smoother instance that follows the sidebar sliders."""
    key = (window, votes, round(confidence, 3))
    if st.session_state.smoother is None or st.session_state.get("smoother_key") != key:
        st.session_state.smoother = GestureSmoother(window=window, min_votes=votes,
                                                    min_confidence=confidence)
        st.session_state.smoother_key = key
    return st.session_state.smoother


def get_stream(source: str, camera_index: int, gesture: str, mirror: bool):
    """Create/destroy the frame source when the user changes a setting."""
    key = (source, camera_index, gesture, mirror)
    if st.session_state.stream_key == key and st.session_state.stream is not None:
        return st.session_state.stream

    if st.session_state.stream is not None:
        try:
            st.session_state.stream.stop()
        except Exception:
            pass
        st.session_state.stream = None

    if source == "摄像头":
        st.session_state.stream = CameraStream(camera_index, mirror=mirror)
    else:
        deck = DemoDeck(DEMO_DIR)
        st.session_state.deck = deck
        deck.draw(None if gesture == "随机" else gesture)
        st.session_state.stream = deck

    st.session_state.stream_key = key
    st.session_state.smoother = None
    return st.session_state.stream


# ------------------------------------------------------------------- sidebar --
def sidebar() -> dict:
    st.sidebar.title("⚙️ 对局设置")

    source = st.sidebar.radio("画面来源", ["摄像头", "演示图片集"],
                              index=["摄像头", "演示图片集"].index(DEFAULT_SOURCE),
                              help="没有摄像头时可用演示模式自动验证整个对局流程")
    camera_index = 0
    gesture = "随机"
    mirror = True
    if source == "摄像头":
        camera_index = st.sidebar.number_input("摄像头序号", 0, 9, 0, 1,
                                               help="多个摄像头时从 0 开始尝试")
        mirror = st.sidebar.checkbox("镜像画面", True,
                                     help="自拍视角更自然，不影响识别结果")
    else:
        gesture = st.sidebar.selectbox("演示出拳", ["随机", "rock", "paper", "scissors"],
                                       format_func=lambda m: "随机" if m == "随机"
                                       else CLASS_ZH[m])
        st.sidebar.caption(f"演示图片来自 {DEMO_DIR.relative_to(ROOT)}")

    mode_label = st.sidebar.radio(
        "预处理方式", ["智能抠手", "中心裁剪"],
        help="智能抠手会用肤色分割把手裁出来；背景杂乱时自动把手以外的像素"
             "刷白（向训练集的白底风格靠拢）。中心裁剪不做抠手，画面干净时更稳。")
    mode = "skin" if mode_label == "智能抠手" else "center"

    st.sidebar.divider()
    st.sidebar.subheader("识别参数")
    confidence = st.sidebar.slider("锁定置信度", 0.35, 0.95, 0.55, 0.01,
                                   help="低于该置信度的帧不参与手势锁定")
    votes = st.sidebar.slider("稳定帧数", 2, 12, 5, 1,
                              help="连续多少帧一致才锁定手势，越大越稳但越慢")
    window = max(votes, st.sidebar.slider("平滑窗口", 3, 20, 7, 1))

    st.sidebar.divider()
    best_of = st.sidebar.selectbox("赛制", [3, 5, 7], index=1,
                                   format_func=lambda n: f"三局两胜" if n == 3
                                   else (f"五局三胜" if n == 5 else "七局四胜"))
    auto_next = st.sidebar.checkbox("自动开始下一回合", True)
    live_preview = st.sidebar.checkbox("空闲时实时预览", False,
                                       help="打开后待命时也持续刷新画面（更耗 CPU）；"
                                            "回合进行中始终会实时刷新")

    st.sidebar.divider()
    st.sidebar.subheader("模型")
    checkpoint = st.sidebar.text_input("权重文件", str(
        DEFAULT_CHECKPOINT.relative_to(ROOT) if DEFAULT_CHECKPOINT.exists()
        else (MODEL_DIR / "best_model.pt").relative_to(ROOT)))
    checkpoint_path = (ROOT / checkpoint).resolve()
    if checkpoint_path.exists():
        st.sidebar.success("已找到权重")
    else:
        st.sidebar.error("未找到权重，请先训练")
    if st.sidebar.button("重新加载模型", width="stretch"):
        st.session_state.predictor = None
        st.session_state.predictor_key = None
        st.rerun()

    return {
        "source": source,
        "camera_index": int(camera_index),
        "gesture": gesture,
        "mirror": bool(mirror),
        "mode": mode,
        "confidence": confidence,
        "votes": votes,
        "window": window,
        "best_of": best_of,
        "auto_next": auto_next,
        "live_preview": live_preview,
        "checkpoint_path": checkpoint_path,
    }


# --------------------------------------------------------------------- main --
def main() -> None:
    ensure_dirs()
    init_state()
    cfg = sidebar()

    st.title("✊ ✋ ✌️ 石头剪刀布 · 摄像头手势对战")
    st.caption("人工智能导论大作业 · 实时手势识别（CNN） + 电脑随机出拳 + 规范判定")

    # ---- model + stream --------------------------------------------------
    try:
        predictor = get_predictor(cfg["checkpoint_path"])
    except FileNotFoundError as exc:
        st.error(f"{exc}")
        st.code("python scripts/download_data.py\npython scripts/train_all.py --quick",
                language="powershell")
        st.stop()

    try:
        stream = get_stream(cfg["source"], cfg["camera_index"], cfg["gesture"],
                            cfg["mirror"])
    except FileNotFoundError as exc:
        st.error(f"无法加载画面来源：{exc}")
        st.stop()

    smoother = get_smoother(cfg["window"], cfg["votes"], cfg["confidence"])
    flow: RoundFlow = st.session_state.flow
    match: Optional[Match] = st.session_state.match

    frame = stream.read()
    if frame is None:
        st.error("摄像头暂无画面。请检查：① 摄像头是否被其他程序占用；② Windows "
                 "隐私设置是否允许应用访问摄像头；③ 换一个摄像头序号；"
                 "或者切换到侧边栏的「演示图片集」。")

    now = time.monotonic()
    phase = flow.phase(now)

    # ---- automatic transitions ------------------------------------------
    if match is not None and not match.finished:
        if phase is RoundPhase.RESOLVED:
            # 计时基准：手动锁定时用 resolved_at；出拳窗口自然结束时用
            # countdown+shoot 的结束时刻，否则 elapsed 恒为 0，回合会卡死。
            base = (flow.resolved_at if flow.resolved_at is not None
                    else flow.started_at + flow.countdown_s + flow.shoot_s)
            elapsed = now - base
            if st.session_state.awaiting and elapsed > 0.4:
                # 出拳窗口结束仍没锁定：本回合作废重来，不消耗赛点
                st.session_state.awaiting = False
                st.session_state.notice = ("没有看清手势，本回合重来："
                                           "把手掌放到画面中间并保持约 1 秒")
                flow.resolve(now)
            elif (not st.session_state.awaiting and cfg["auto_next"]
                    and elapsed > RESULT_HOLD_S):
                if cfg["source"] == "演示图片集" and st.session_state.deck:
                    st.session_state.deck.draw(
                        None if cfg["gesture"] == "随机" else cfg["gesture"])
                flow.start(now)
                st.session_state.awaiting = True
                smoother.reset()
                phase = RoundPhase.COUNTDOWN

    # ---- per-frame inference --------------------------------------------
    prediction = None
    in_round = (match is not None and not match.finished
                and phase in (RoundPhase.SHOOT, RoundPhase.RESOLVED))
    if frame is not None and (in_round or cfg["live_preview"]):
        prediction = predictor.predict(frame, mode=cfg["mode"])

    # lock the gesture during the shoot window
    if (frame is not None and match is not None and not match.finished
            and phase is RoundPhase.SHOOT and st.session_state.awaiting
            and prediction is not None):
        locked = smoother.update(prediction.label, prediction.confidence)
        if locked:
            result = match.play_round(Move.from_label(locked), prediction.confidence)
            st.session_state.last_result = result
            st.session_state.awaiting = False
            st.session_state.notice = None
            flow.resolve(now)
            smoother.reset()
            phase = RoundPhase.RESOLVED
            if match.finished and not st.session_state.celebrated:
                st.session_state.celebrated = True

    # ---- header metrics --------------------------------------------------
    if match is None:
        score_text = "— : —"
        round_text = "未开始"
    else:
        score_text = f"{match.player_score} : {match.computer_score}"
        round_text = (f"第 {match.rounds_played} 回合 · "
                      f"{'已结束' if match.finished else '进行中'}")

    phase_zh = {
        RoundPhase.IDLE: "待命",
        RoundPhase.COUNTDOWN: "倒计时",
        RoundPhase.SHOOT: "请出拳",
        RoundPhase.RESOLVED: "本回合结束",
    }[phase]

    latency = prediction.latency_ms if prediction else 0.0
    cols = st.columns(4)
    cols[0].metric("比分（你 : 电脑）", score_text)
    cols[1].metric("进度", round_text)
    cols[2].metric("当前阶段", phase_zh)
    cols[3].metric("单帧推理", f"{latency:.1f} ms")

    if st.session_state.notice:
        st.warning(st.session_state.notice)

    # ---- layout ----------------------------------------------------------
    left, right = st.columns([3, 2], gap="large")

    truth = st.session_state.deck.truth if (
        cfg["source"] == "演示图片集" and st.session_state.deck) else None
    result_for_banner = (st.session_state.last_result
                         if phase is RoundPhase.RESOLVED else None)

    with left:
        if frame is not None:
            shown = annotate(frame, phase, 0 if phase is not RoundPhase.COUNTDOWN
                             else flow.countdown_number(now),
                             prediction, result_for_banner, truth)
            st.image(bgr_to_rgb(shown), channels="RGB", width="stretch")
        else:
            st.info("等待画面…")
        if phase is RoundPhase.SHOOT and st.session_state.awaiting:
            st.progress(0.0, text="正在识别手势…保持不动即可锁定")

    with right:
        render_panel(match, phase, prediction, cfg)

    st.divider()
    render_history(match)

    if match is not None and match.finished and not st.session_state.celebrated:
        st.session_state.celebrated = True
        if match.winner == "player":
            st.balloons()

    # ---- keep the loop alive for realtime video --------------------------
    # 回合进行中要持续刷新；本回合结束后若开了自动续局，也要继续刷新，
    # 否则页面静止，下一回合永远不会开始。
    busy = (match is not None and not match.finished
            and phase in (RoundPhase.COUNTDOWN, RoundPhase.SHOOT))
    waiting_next = (match is not None and not match.finished
                    and phase is RoundPhase.RESOLVED
                    and (st.session_state.awaiting or cfg["auto_next"]))
    if frame is not None and (busy or waiting_next or cfg["live_preview"]):
        time.sleep(0.03)
        st.rerun()


def render_panel(match: Optional[Match], phase: RoundPhase, prediction,
                 cfg: dict) -> None:
    st.subheader("对局控制")
    cols = st.columns(2)

    if match is None or match.finished:
        label = "开始新对局" if match is None else "再来一局"
        if cols[0].button(label, type="primary", width="stretch"):
            new_match = Match(best_of=cfg["best_of"], seed=None)
            st.session_state.match = new_match
            st.session_state.last_result = None
            st.session_state.notice = None
            st.session_state.celebrated = False
            st.session_state.flow.reset()
            if cfg["source"] == "演示图片集" and st.session_state.deck:
                st.session_state.deck.draw(
                    None if cfg["gesture"] == "随机" else cfg["gesture"])
            st.session_state.flow.start()
            st.session_state.awaiting = True
            st.session_state.smoother = None
            st.rerun()
        if match is not None and cols[1].button("清空比分", width="stretch"):
            match.reset()
            st.session_state.last_result = None
            st.session_state.flow.reset()
            st.session_state.awaiting = False
            st.rerun()
    else:
        if cols[0].button("开始本回合", width="stretch",
                          disabled=phase not in (RoundPhase.IDLE,
                                                 RoundPhase.RESOLVED)):
            if cfg["source"] == "演示图片集" and st.session_state.deck:
                st.session_state.deck.draw(
                    None if cfg["gesture"] == "随机" else cfg["gesture"])
            st.session_state.flow.start()
            st.session_state.awaiting = True
            st.session_state.notice = None
            st.session_state.smoother = None
            st.rerun()
        if cols[1].button("结束对局", width="stretch"):
            match.reset()
            st.session_state.match = None
            st.session_state.last_result = None
            st.session_state.flow.reset()
            st.session_state.awaiting = False
            st.rerun()

    result: Optional[RoundResult] = st.session_state.last_result
    if result is not None:
        st.markdown("#### 本回合")
        c1, c2 = st.columns(2)
        c1.metric("你", f"{result.player.emoji} {result.player.zh}")
        c2.metric("电脑", f"{result.computer.emoji} {result.computer.zh}")
        tone = {Outcome.WIN: "success", Outcome.LOSE: "error",
                Outcome.DRAW: "warning"}[result.outcome]
        getattr(st, tone)(f"**{result.outcome.zh}** — {result.headline}")

    if match is not None and match.finished:
        winner = {"player": "🎉 你赢下了整局！", "computer": "💻 电脑赢下了整局",
                  "tie": "🤝 平局"}[match.winner]
        st.success(f"{winner}  最终比分 {match.player_score} : "
                   f"{match.computer_score}")

    if prediction is not None:
        st.markdown("#### 识别结果")
        mode_zh = {"skin": "智能抠手", "skin_white": "智能抠手 + 白底化",
                   "center": "中心裁剪"}.get(prediction.used_mode,
                                             prediction.used_mode)
        st.caption(f"预处理：{mode_zh}"
                   f" · 置信度 {prediction.confidence:.1%}"
                   f" · {prediction.latency_ms:.0f} ms")
        for index, name in enumerate(CLASSES):
            st.progress(float(prediction.probs[index]),
                        text=f"{CLASS_ZH[name]}  {prediction.probs[index]:.1%}")
        with st.expander("模型实际看到的输入（96×96）"):
            if prediction.input_rgb is not None:
                st.image(prediction.input_rgb, width=160)
            st.caption("智能抠手会把肤色区域裁出来放到白底上，与训练集分布更接近。")


def render_history(match: Optional[Match]) -> None:
    st.subheader("回合记录")
    if match is None or not match.rounds:
        st.caption("还没有打完的回合。点击「开始新对局」并按提示出拳。")
        return
    import pandas as pd

    table = pd.DataFrame([r.to_row() for r in match.rounds])
    st.dataframe(table, width="stretch", hide_index=True)
    wins = sum(1 for r in match.rounds if r.outcome is Outcome.WIN)
    losses = sum(1 for r in match.rounds if r.outcome is Outcome.LOSE)
    draws = sum(1 for r in match.rounds if r.outcome is Outcome.DRAW)
    st.caption(f"胜 {wins} · 负 {losses} · 平 {draws}（平局不计入赛点，自动重赛）")


if __name__ == "__main__":
    main()