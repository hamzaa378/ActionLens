@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
set "BATCH_COUNT=%~1"
if not defined BATCH_COUNT set "BATCH_COUNT=5"
echo Batch acquisition: up to five original EPIC videos. No interactive prompts.
"%ACTIONLENS_PY_EXE%" scripts\batch_acquisition_v250.py --mode acquire --count "%BATCH_COUNT%"
exit /b %errorlevel%
