@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENCV_OPENCL_RUNTIME=disabled"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m unittest discover -s tests -v || exit /b 1
".venv\Scripts\python.exe" panel.py --self-check || exit /b 1
echo Offline checks passed.
