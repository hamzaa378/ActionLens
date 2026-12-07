@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Train-only P02/P03/P04 leave-one-participant-out ablation.
echo It reads EPIC_100_train annotations ONLY for the three training videos.
echo It DOES NOT fit using P05/P06 or P01_11 and DOES NOT replace the v0.15 model.
"%ACTIONLENS_PY_EXE%" scripts\ml_diagnostics_v170.py --mode train-lopo --manifest "datasets\manifests\actionlens_v150_locked_protocol.json"
exit /b %errorlevel%
