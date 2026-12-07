@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v200_temporal_context.py" -q
if errorlevel 1 exit /b 2
call "RUN_110_VERIFY_V190_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V200_SOURCE_GATE: PASS (no-update replay and fixed context diagnostics; CUDA runs pending)
exit /b 0
