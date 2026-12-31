@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENCV_OPENCL_RUNTIME=disabled"
set "PYTHONUTF8=1"
set "CARGO_BUILD_JOBS=2"
if exist "out\rust\bin\cargo.exe" (
    set "CARGO_HOME=%CD%\out\cargo"
    set "PATH=%CD%\out\rust\bin;%PATH%"
)
cargo test --manifest-path native\Cargo.toml --offline --locked || exit /b 1
cargo build --manifest-path native\Cargo.toml --release --offline --locked || exit /b 1
set "ASURA_RUST_TILES=0"
".venv\Scripts\python.exe" tools\verify_rust_tiles.py || exit /b 1
set "ASURA_RUST_TILES=1"
set "ASURA_DAGUO_FAST="
".venv\Scripts\python.exe" tools\verify_daguo_fast.py || exit /b 1
call check.cmd || exit /b 1
