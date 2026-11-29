@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v320_third_cache.py" -q
if errorlevel 1 exit /b 2
call "RUN_163_VERIFY_V310_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V320_SOURCE_GATE: PASS (class cache and coverage; native CUDA pending)
exit /b 0
