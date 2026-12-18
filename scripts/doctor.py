"""一键环境自检：依赖、模型、摄像头、数据集是否就绪。

用法::

    python scripts/doctor.py

任何一项 ERROR 都会让进程以非 0 退出，方便写进验收脚本。
"""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "streamlit": "streamlit",
    "pandas": "pandas",
    "torch": "torch",
    "torchvision": "torchvision",
}

MARK = {"ok": "[ OK ]", "warn": "[WARN]", "err": "[FAIL]"}


def _enable_utf8_console() -> None:
    """Windows 控制台默认 GBK，会让中文输出变成乱码。"""
    if sys.platform == "win32":
        import os

        os.system("chcp 65001 > nul")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover - 老版本 Python
        pass


class Report:
    def __init__(self) -> None:
        self.errors = 0
        self.warns = 0

    def line(self, level: str, title: str, detail: str = "") -> None:
        print(f"{MARK[level]} {title}{(' — ' + detail) if detail else ''}")
        if level == "err":
            self.errors += 1
        elif level == "warn":
            self.warns += 1


def check_deps(report: Report) -> None:
    print("\n== 1. Python 依赖 ==")
    report.line(
        "ok",
        "Python 解释器",
        f"{platform.python_version()} @ {sys.executable}",
    )
    for module, pip_name in REQUIRED.items():
        try:
            mod = importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - 自检需要报告任何异常
            report.line("err", pip_name, f"导入失败：{type(exc).__name__}: {exc}")
            continue
        version = getattr(mod, "__version__", "?")
        report.line("ok", pip_name, str(version))

    print("\n   版本若与 requirements.txt 不一致，可执行：")
    print(f"   {Path(sys.executable).parent / 'python'} -m pip install -r requirements.txt")


def check_model(report: Report) -> None:
    print("\n== 2. 模型权重 ==")
    from rps.config import DEFAULT_CHECKPOINT, MODEL_DIR

    if not DEFAULT_CHECKPOINT.exists():
        report.line(
            "err",
            "models/best_model.pt",
            "不存在；请运行 python scripts/train_all.py --quick 或从仓库获取",
        )
        return
    size = DEFAULT_CHECKPOINT.stat().st_size / 1024 / 1024
    report.line("ok", "models/best_model.pt", f"{size:.2f} MB")

    try:
        import numpy as np

        from rps.vision import Predictor

        predictor = Predictor(DEFAULT_CHECKPOINT)
        frame = np.full((480, 640, 3), 208, dtype=np.uint8)
        prediction = predictor.predict(frame)
        report.line(
            "ok",
            "模型推理",
            f"空白帧 -> {prediction.label} {prediction.confidence:.0%} "
            f"({prediction.latency_ms:.1f} ms/帧)",
        )
    except Exception as exc:  # noqa: BLE001
        report.line("err", "模型推理", f"{type(exc).__name__}: {exc}")

    extras = sorted(p.name for p in MODEL_DIR.glob("rps_*.pt"))
    if extras:
        report.line("ok", "对比实验权重", ", ".join(extras))
    else:
        report.line("warn", "对比实验权重", "未找到 rps_*.pt，复现实验需要先训练")


def check_camera(report: Report) -> None:
    print("\n== 3. 摄像头 ==")
    try:
        from rps.vision import CameraStream, list_camera_indexes
    except Exception as exc:  # noqa: BLE001
        report.line("err", "摄像头模块", f"{type(exc).__name__}: {exc}")
        return

    indexes = list_camera_indexes(max_index=4)
    if not indexes:
        report.line("warn", "摄像头", "未发现可用摄像头；仍可用「演示图片集」模式或命令行 --images")
        return
    report.line("ok", "摄像头编号", str(indexes))

    try:
        import time

        from rps.vision import crop_hand

        camera = CameraStream(index=indexes[0], width=640, height=480)
        try:
            deadline = time.time() + 8
            frame = None
            while frame is None and time.time() < deadline:
                frame = camera.read()
                if frame is None:
                    time.sleep(0.1)
            if frame is None:
                raise RuntimeError(camera.error or "8 秒内没有收到画面")

            crop, bbox = crop_hand(frame)
            t0 = time.time()
            n = 0
            while time.time() - t0 < 1.0:
                if camera.read() is None:
                    break
                n += 1
                time.sleep(0.02)
            fps = n / max(time.time() - t0, 1e-6)
        finally:
            camera.stop()

        report.line(
            "ok",
            "取帧",
            f"{frame.shape[1]}x{frame.shape[0]}，约 {fps:.0f} FPS",
        )
        if bbox is None:
            report.line("warn", "画面内容", "没检测到肤色区域：光线太暗、镜头被遮挡，或手没伸进画面")
        else:
            report.line("ok", "手势区域", f"检测到 {crop.shape[1]}x{crop.shape[0]} 的裁剪区域 {bbox}")
    except Exception as exc:  # noqa: BLE001
        report.line("err", "取帧", f"{type(exc).__name__}: {exc}")


def check_data(report: Report) -> None:
    print("\n== 4. 数据集与划分 ==")
    from rps.config import CLASSES, RAW_DIR, SPLIT_DIR

    for split in ("train", "test"):
        missing = [c for c in CLASSES if not (RAW_DIR / split / c).is_dir()]
        if missing:
            report.line("warn", f"data/raw/{split}", f"缺少类别目录：{missing}（python scripts/download_data.py）")
        else:
            counts = {c: len(list((RAW_DIR / split / c).glob("*.png"))) for c in CLASSES}
            report.line("ok", f"data/raw/{split}", str(counts))

    split_file = SPLIT_DIR / "split_seed42.json"
    if split_file.exists():
        report.line("ok", "data/splits/split_seed42.json", "已固定数据划分")
    else:
        report.line("warn", "数据划分文件", "缺失时会按种子重建，不影响运行")


def main() -> int:
    _enable_utf8_console()
    print(f"项目目录：{ROOT}")
    report = Report()
    check_deps(report)
    check_model(report)
    check_camera(report)
    check_data(report)

    print("\n== 结论 ==")
    if report.errors:
        print(f"存在 {report.errors} 个错误、{report.warns} 个警告，请按上面的提示修复后再启动。")
        return 1
    print(f"没有错误（{report.warns} 个警告）。可以启动：streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())