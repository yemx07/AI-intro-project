@echo off
chcp 65001 >nul
rem ============================================================
rem  一键启动（Windows）：双击本文件，或在终端执行  .\start.bat
rem
rem  解释器查找顺序：
rem    1) 参数      .\start.bat "C:\...\python.exe"
rem    2) 环境变量  set RPS_PYTHON=C:\...\python.exe
rem    3) 仓库内     .venv\Scripts\python.exe
rem    4) PATH 上的  python / py
rem    5) 自动扫描   %USERPROFILE%\anaconda3\envs\*\python.exe
rem       （挑第一个装了 streamlit + cv2 + torch 的）
rem
rem  换端口： set RPS_PORT=8600 && .\start.bat
rem ============================================================
setlocal
cd /d "%~dp0"

set "PY="
if not "%~1"=="" set "PY=%~1"
if not defined PY if defined RPS_PYTHON set "PY=%RPS_PYTHON%"
if not defined PY if exist ".venv\Scripts\python.exe" call :probe ".venv\Scripts\python.exe"
if not defined PY call :probe python
if not defined PY call :probe py
if not defined PY goto :scan_envs
goto :check

:probe
"%~1" -c "import streamlit, cv2, torch" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b 0

:scan_envs
for /d %%D in ("%USERPROFILE%\anaconda3\envs\*") do (
    if exist "%%~fD\python.exe" (
        if not defined PY (
            "%%~fD\python.exe" -c "import streamlit, cv2, torch" >nul 2>nul
            if not errorlevel 1 set "PY=%%~fD\python.exe"
        )
    )
)
if not defined PY goto :no_python

:check
"%PY%" -c "import sys" >nul 2>nul
if errorlevel 1 goto :no_python

"%PY%" -c "import streamlit, cv2, torch" >nul 2>nul
if errorlevel 1 goto :no_deps

if not defined RPS_PORT set "RPS_PORT=8501"

echo.
echo [RPS] 解释器 : %PY%
echo [RPS] 端口   : %RPS_PORT%
echo [RPS] 浏览器打开 http://localhost:%RPS_PORT%   （Ctrl+C 结束）
echo.

"%PY%" -m streamlit run "app\streamlit_app.py" --server.port %RPS_PORT%
exit /b %errorlevel%

:no_python
echo.
echo [ERROR] 没有找到可用的 Python（或都没有装依赖）。
echo.
echo   1) 用 Anaconda 环境时，把解释器路径作为参数传进来，例如：
echo        start.bat "%%USERPROFILE%%\anaconda3\envs\AI-intro\python.exe"
echo   2) 或先创建虚拟环境再运行：
echo        python -m venv .venv
echo        .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
exit /b 1

:no_deps
echo.
echo [ERROR] 这个解释器缺依赖：%PY%
echo.
echo   修复： "%PY%" -m pip install -r requirements.txt
echo   自检： "%PY%" scripts\doctor.py
echo.
pause
exit /b 1