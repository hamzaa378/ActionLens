@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
set "BATCH_COUNT=%~1"
if not defined BATCH_COUNT set "BATCH_COUNT=5"
set "WORKERS=%~2"
if not defined WORKERS set "WORKERS=3"
"%ACTIONLENS_PY_EXE%" scripts\second_batch_v280.py --mode acquire --count "%BATCH_COUNT%" --workers "%WORKERS%"
exit /b %errorlevel%
