@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_*.py" -q
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\split_integrity_v070.py
if errorlevel 1 exit /b 2
echo V110_SOURCE_GATE: PASS (performance diagnostics; no change to TSM weights or accepted MP4)
exit /b 0
