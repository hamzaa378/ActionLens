@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v210_adaptive_context.py" -q
if errorlevel 1 exit /b 2
call "RUN_117_VERIFY_V200_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V210_SOURCE_GATE: PASS (adaptive context source; native CUDA pending)
exit /b 0
