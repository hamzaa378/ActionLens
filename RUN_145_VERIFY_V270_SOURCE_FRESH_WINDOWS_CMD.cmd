@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v270_expanded_evaluation.py" -q
if errorlevel 1 exit /b 2
call "RUN_141_VERIFY_V260_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V270_SOURCE_GATE: PASS (fixed CPU evaluation; real-data scoring pending)
exit /b 0
