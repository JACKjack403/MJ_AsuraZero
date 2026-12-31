@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "ASURA_BACKGROUND=0"
call run.cmd
