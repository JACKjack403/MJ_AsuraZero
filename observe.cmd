@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENCV_OPENCL_RUNTIME=disabled"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" observe.py %*
pause
