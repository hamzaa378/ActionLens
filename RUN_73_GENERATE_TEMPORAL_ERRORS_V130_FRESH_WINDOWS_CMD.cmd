@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Post-hoc P01_11 analysis only. Ground truth is used for diagnosis, NEVER for model selection.
echo A previously generated v0.12 post-hoc comparison is required.
"%ACTIONLENS_PY_EXE%" scripts\temporal_error_review_v130.py --mode generate --video-id P01_11
exit /b %errorlevel%
