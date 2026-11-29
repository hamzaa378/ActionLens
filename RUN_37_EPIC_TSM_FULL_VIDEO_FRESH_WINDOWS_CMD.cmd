@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Full P01_11 TSM inference: 281 overlapping windows; may take substantial time.
echo This does not download any dataset, checkpoint or external dependencies.
set /p CONFIRM=Type FULL to run official-model inference over the full video: 
if /I not "%CONFIRM%"=="FULL" (echo Cancelled.& exit /b 2)
"%ACTIONLENS_PY_EXE%" scripts\run_epic_tsm_v080.py --mode infer --max-windows 0 --device auto
exit /b %errorlevel%
