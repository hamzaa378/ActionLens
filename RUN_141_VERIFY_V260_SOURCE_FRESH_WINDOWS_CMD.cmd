@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v260_expanded_cache.py" -q
if errorlevel 1 exit /b 2
call "RUN_137_VERIFY_V250_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V260_SOURCE_GATE: PASS (expanded probability cache; CUDA pending)
exit /b 0
