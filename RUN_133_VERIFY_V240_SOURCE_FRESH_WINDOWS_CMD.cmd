@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v240_event_consolidation.py" -q
if errorlevel 1 exit /b 2
call "RUN_129_VERIFY_V230_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V240_SOURCE_GATE: PASS (CPU event consolidation; no weights changed)
exit /b 0
