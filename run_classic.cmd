@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "ASURA_RUST_DECISION=0"
set "ASURA_DECISION_WORKER="
call run.cmd
