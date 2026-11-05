@echo off
setlocal

rem This script must sit in the project root directory.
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
echo Starting "18-class Chinese herbal medicine recognition system"...
echo Interpreter: %PY%
echo.

"%PY%" main.py
set "EXIT_CODE=%errorlevel%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Exit code: %EXIT_CODE%
    echo If the window closes too fast, please send a screenshot of the error above.
    echo.
    pause
)

endlocal
