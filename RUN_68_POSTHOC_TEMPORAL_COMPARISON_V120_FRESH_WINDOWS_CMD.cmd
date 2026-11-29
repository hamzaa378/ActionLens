@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo EXPLORATORY P01_11 only. NEVER optimize presets from this already-inspected validation video.
"%ACTIONLENS_PY_EXE%" scripts\temporal_experiments_v120.py --mode posthoc --video-id P01_11
exit /b %errorlevel%
