@echo off
setlocal
cd /d "%~dp0"

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

set "PY="
where python >nul 2>nul
if errorlevel 1 (
    if exist ".venv_cuda\Scripts\python.exe" (
        set "PY=.venv_cuda\Scripts\python.exe"
    )
) else (
    set "PY=python"
)

if "%PY%"=="" (
    echo [ERROR] Python not found. Please install Anaconda or add python to PATH.
    echo.
    pause
    exit /b 1
)

if not exist "main.py" (
    echo [ERROR] main.py not found. Put this .bat in the project root directory.
    echo.
    pause
    exit /b 1
)

echo.
echo 正在启动“18 类中药材识别系统”...
echo 解释器: %PY%
echo.

"%PY%" main.py
set "EXIT_CODE=%errorlevel%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo 程序退出码: %EXIT_CODE%
    echo 若窗口一闪而过，请把上方错误截图发我。
    echo.
    pause
)

endlocal