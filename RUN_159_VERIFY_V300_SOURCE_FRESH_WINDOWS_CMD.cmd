@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v300_second_evaluation.py" -q
if errorlevel 1 exit /b 2
call "RUN_155_VERIFY_V290_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V300_SOURCE_GATE: PASS (second batch CPU evaluation; real data pending)
exit /b 0
