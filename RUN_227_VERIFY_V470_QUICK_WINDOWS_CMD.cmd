@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v470_*.py" -q
if errorlevel 1 exit /b 2
echo V470_FOCUSED_GATE: PASS - not cumulative verification
exit /b 0
