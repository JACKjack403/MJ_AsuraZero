@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENCV_OPENCL_RUNTIME=disabled"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" panel.py
if errorlevel 1 (
    echo Launch failed. See README.md for environment setup.
    pause
    exit /b 1
)
