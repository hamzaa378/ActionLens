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
echo V180_SOURCE_GATE: PASS ^(guarded head-only train and train-only diagnostics; pretrained TSM unchanged^)
exit /b 0
