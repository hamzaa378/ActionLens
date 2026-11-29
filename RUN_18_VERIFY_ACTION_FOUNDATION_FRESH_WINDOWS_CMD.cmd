@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_*.py" -q
if errorlevel 1 exit /b 2
call "RUN_14_EPIC_ACTION_DIAGNOSTIC_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
call "RUN_16_BUILD_ACTION_WINDOWS_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
call "RUN_15_ACTION_MODEL_READINESS_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo ACTION_FOUNDATION_GATE: PASS (ground-truth diagnostic + action windows; NO model inference yet)
exit /b 0
