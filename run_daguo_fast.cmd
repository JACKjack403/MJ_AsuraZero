@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENCV_OPENCL_RUNTIME=disabled"
set "PYTHONUTF8=1"
set "ASURA_RUST_TILES=1"
set "ASURA_DAGUO_FAST=1"
if /i "%~1"=="--self-check" goto check
call run.cmd
exit /b %errorlevel%

:check
".venv\Scripts\python.exe" -c "import daguo_search as s; raise SystemExit(0 if s.FAST else 'Build native library with check_rust.cmd first.')" || exit /b 1
".venv\Scripts\python.exe" panel.py --self-check
exit /b %errorlevel%
