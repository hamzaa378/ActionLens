@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_*.py" -q
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\prepare_epic_official_v060.py
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\check_ml_environment.py
if errorlevel 1 exit /b 2
echo ACTIONLENS_V060_SOURCE_GATE: PASS (generic model and EPIC adapter foundations; NO verified EPIC inference)
exit /b 0
