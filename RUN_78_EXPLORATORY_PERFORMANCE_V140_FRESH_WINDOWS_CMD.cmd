@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo This is a POSTHOC exploratory P01_11 diagnostic. NOT an independent/held-out benchmark.
echo The existing model-only candidate must be frozen first using RUN_77.
"%ACTIONLENS_PY_EXE%" scripts\advanced_statistics_v140.py --mode posthoc --video-id P01_11
exit /b %errorlevel%
