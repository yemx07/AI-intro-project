"""摄像头自检脚本：确认 cv2 / torch 装好、摄像头能开。

用法（在项目根目录）：
    & "C:\\Users\\36822\\anaconda3\\envs\\AI-intro\\python.exe" scripts\\camera_test.py
或 VS Code 里打开本文件按 Ctrl+F5。
"""

import sys
import time


def check_imports() -> bool:
    ok = True
    for name, label in (("cv2", "OpenCV"), ("torch", "PyTorch")):
        try:
            mod = __import__(name)
            print(f"[OK]   {label:<8} {mod.__version__}")
        except ImportError:
            print(f"[FAIL] {label:<8} 未安装 —— 缺 {name} 模块")
            ok = False
    if not ok:
        print("\n先把缺的包装上，再跑这个脚本。")
    return ok


def main() -> int:
    print(f"解释器: {sys.executable}")
    print(f"版本  : {sys.version.split()[0]}")
    print("-" * 50)
    if not check_imports():
        return 1

    import cv2

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows 上 DSHOW 开得最快
    if not cap.isOpened():
        print("\n[FAIL] 打不开摄像头 index=0。可能原因：")
        print("  1) 别的程序（微信/钉钉/Zoom/浏览器）正在占用")
        print("  2) Windows 设置 → 隐私和安全性 → 相机 → 允许应用访问相机")
        print("  3) 笔记本有挡板/快捷键（Fn+F8 之类）关掉了摄像头")
        return 2

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK]   摄像头已打开 {w}x{h}，窗口里按 q 退出")

    start, frames = time.time(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[FAIL] 读帧失败")
                break
            frames += 1
            cv2.putText(
                frame,
                f"{frames / max(time.time() - start, 1e-6):.1f} FPS",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.imshow("camera test - press q", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if time.time() - start > 30:  # 最多跑 30 秒，避免忘关
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[OK]   平均 {frames / max(time.time() - start, 1e-6):.1f} FPS，摄像头正常")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())