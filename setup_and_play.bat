@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 石头剪刀布 - 一键安装并启动
cd /d "%~dp0"

set "RPS_PORT=8501"
if not "%~1"=="" set "RPS_PORT=%~1"

echo ==================================================
echo    石头剪刀布 · 摄像头手势对战
echo    首次运行会自动创建 .venv 并安装依赖
echo    （约 1.5 GB，5-10 分钟，只需一次）
echo ==================================================
echo.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :have_venv

echo [1/4] 查找 Python ...
set "BASE_PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)"') do set "BASE_PY=%%P"
)
if not defined BASE_PY (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    for /f "delims=" %%P in ('python -c "import sys;print(sys.executable)"') do set "BASE_PY=%%P"
  )
)
if not defined BASE_PY (
  echo.
  echo [错误] 没有找到可用的 Python 3.10+。
  echo   请到 https://www.python.org/downloads/ 下载安装，
  echo   安装时务必勾选 "Add python.exe to PATH"，装好后重新双击本文件。
  echo.
  echo   如果本机已有 Anaconda，也可以直接运行：
  echo     start.bat "C:\Users\你的用户名\anaconda3\envs\AI-intro\python.exe"
  echo.
  pause
  exit /b 1
)
echo       使用: %BASE_PY%

echo [2/4] 创建虚拟环境 .venv ...
"%BASE_PY%" -m venv ".venv"
if errorlevel 1 (
  echo [错误] 创建虚拟环境失败，请把上面的报错截图发给作者。
  pause
  exit /b 1
)

:have_venv
echo [3/4] 安装依赖（首次较慢，请耐心等待）...
"%VENV_PY%" -m pip install --upgrade pip --quiet
"%VENV_PY%" -m pip install -r "requirements.txt"
if errorlevel 1 (
  echo.
  echo [提示] 默认源安装失败，改用清华镜像重试...
  "%VENV_PY%" -m pip install -r "requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
)
"%VENV_PY%" -c "import streamlit, cv2, torch, torchvision" >nul 2>nul
if errorlevel 1 (
  echo [错误] 依赖安装不完整，请把上面的报错截图发给作者。
  pause
  exit /b 1
)

if not exist "data\raw\test\paper" (
  echo.
  echo [4/4] 下载 RPS 数据集（约 220 MB）...
  "%VENV_PY%" "scripts\download_data.py"
  if errorlevel 1 (
    echo [错误] 数据集下载失败，请检查网络后重试。
    pause
    exit /b 1
  )
) else (
  echo [4/4] 数据集已存在，跳过下载。
)

echo.
echo 运行用来自检 ...
"%VENV_PY%" "scripts\doctor.py"
if errorlevel 1 (
  echo.
  echo [警告] 自检发现错误，请按上面的提示处理；仍可尝试启动。
  pause
)

echo.
echo 启动应用，浏览器地址: http://localhost:%RPS_PORT%
echo 关闭这个窗口即退出程序。
echo.
"%VENV_PY%" -m streamlit run "app\streamlit_app.py" --server.port %RPS_PORT%
pause