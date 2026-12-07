@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
set "BATCH_COUNT=%~1"
if not defined BATCH_COUNT set "BATCH_COUNT=5"
"%ACTIONLENS_PY_EXE%" scripts\batch_acquisition_v250.py --mode plan --count "%BATCH_COUNT%"
exit /b %errorlevel%
