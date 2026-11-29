@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Building fixed model-only temporal candidates. No ground truth or GPU run.
"%ACTIONLENS_PY_EXE%" scripts\temporal_experiments_v120.py --mode model-only --video-id P01_11
exit /b %errorlevel%
