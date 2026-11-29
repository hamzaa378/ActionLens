@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo POST-HOC exploratory validation of P01_11. Does not tune weights, thresholds, or video highlights.
"%ACTIONLENS_PY_EXE%" scripts\model_statistics_v110.py --mode posthoc --video-id P01_11
exit /b %errorlevel%
