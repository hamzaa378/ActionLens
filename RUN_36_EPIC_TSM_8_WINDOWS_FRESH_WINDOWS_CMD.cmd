@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo This will import separately cloned EPIC research code and load the weights ONLY with weights_only=True.
echo The model may be blocked by legacy source, incompatible checkpoint, or non-tensor serialization.
echo No fallback to untrusted pickle, random model weights, or Kinetics labels will occur.
set /p CONFIRM=Type INFER to run a small EPIC TSM inference pilot: 
if /I not "%CONFIRM%"=="INFER" (echo Cancelled.& exit /b 2)
"%ACTIONLENS_PY_EXE%" scripts\run_epic_tsm_v080.py --mode infer --max-windows 8 --device auto
exit /b %errorlevel%
