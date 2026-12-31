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
cargo test --manifest-path native\vision\Cargo.toml --offline --locked || exit /b 1
cargo build --manifest-path native\vision\Cargo.toml --release --offline --locked || exit /b 1
set "ASURA_BACKGROUND=1"
".venv\Scripts\python.exe" -c "import vision_native as v; raise SystemExit(v.COUNTER is None)" || exit /b 1
set "ASURA_RUST_TILES=0"
".venv\Scripts\python.exe" tools\verify_rust_tiles.py || exit /b 1
set "ASURA_RUST_TILES=1"
set "ASURA_DAGUO_FAST="
set "ASURA_RUST_DECISION=1"
set "ASURA_DECISION_WORKER="
".venv\Scripts\python.exe" tools\verify_daguo_fast.py || exit /b 1
".venv\Scripts\python.exe" decision_process.py || exit /b 1
".venv\Scripts\python.exe" tools\verify_native_score.py || exit /b 1
".venv\Scripts\python.exe" tools\verify_native_policy.py || exit /b 1
set "ASURA_DECISION_WORKER=1"
".venv\Scripts\python.exe" -m unittest tests.test_native_table tests.test_native_search tests.test_native_score tests.test_native_policy tests.test_native_attack tests.test_decision_process tests.test_daguo_regression tests.test_soul_stage4 || exit /b 1
set "ASURA_DECISION_WORKER="
call check.cmd || exit /b 1
