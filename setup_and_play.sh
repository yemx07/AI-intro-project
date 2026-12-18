#!/usr/bin/env bash
# 一键安装并启动（macOS / Linux）。用法：bash setup_and_play.sh [端口]
set -e
cd "$(dirname "$0")"
PORT="${1:-8501}"

PY=""
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$c"
      break
    fi
  done
  if [ -z "$PY" ]; then
    echo "没有找到 Python 3.10+，请先安装：https://www.python.org/downloads/"
    exit 1
  fi
  echo "[1/4] 创建虚拟环境 .venv ..."
  "$PY" -m venv .venv
  PY=".venv/bin/python"
  echo "[2/4] 安装依赖（首次约 5-10 分钟）..."
  "$PY" -m pip install --upgrade pip -q
  "$PY" -m pip install -r requirements.txt ||
    "$PY" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

if [ ! -d "data/raw/test/paper" ]; then
  echo "[3/4] 下载数据集（约 220 MB）..."
  "$PY" scripts/download_data.py
else
  echo "[3/4] 数据集已存在，跳过下载。"
fi

echo "[4/4] 自检 ..."
"$PY" scripts/doctor.py || echo "[警告] 自检发现问题，请按提示处理；仍可尝试启动。"

echo
echo "启动应用：http://localhost:${PORT}   （Ctrl+C 退出）"
exec "$PY" -m streamlit run app/streamlit_app.py --server.port "$PORT"