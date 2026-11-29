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
"%ACTIONLENS_PY_EXE%" scripts\check_epic_tsm_assets_v070.py
if errorlevel 1 exit /b 2
echo ACTIONLENS_V080_SOURCE_GATE: PASS ^(161+ regression tests; actual EPIC checkpoint inference still requires RUN_35 and RUN_36^)
exit /b 0
