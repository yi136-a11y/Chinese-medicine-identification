@echo off
chcp 936 >nul
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

set "PY="
if exist ".venv_cuda\Scripts\python.exe" (
    set "PY=.venv_cuda\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)

if "%PY%"=="" (
    echo [ERROR] 未找到 Python，请安装 Python 3.10+ 或配置 Anaconda 环境。
    pause
    exit /b 1
)

if not exist "artifacts\full_training\best_model.pth" (
    echo [提示] 尚未检测到正式权重 artifacts\full_training\best_model.pth
    echo 可先运行: python scripts\download_weights.py
    echo 或自行训练: python scripts\train_full_manifest.py
    echo.
)

"%PY%" main.py
if errorlevel 1 pause
endlocal