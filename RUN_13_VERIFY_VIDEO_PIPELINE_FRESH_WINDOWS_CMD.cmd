@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_*.py" -q
if errorlevel 1 exit /b 2
call "RUN_11_GENERATE_SYNTHETIC_VIDEO_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
call "RUN_12_PREVIEW_VIDEO_BASELINE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo VIDEO_PIPELINE_GATE: PASS synthetic smoke only; real dataset video evaluation NOT VERIFIED.
exit /b 0
