@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v330_proxy_pilot.py" -q
if errorlevel 1 exit /b 2
call "RUN_169_VERIFY_V320_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V330_SOURCE_GATE: PASS (bounded train-only proxy pilot; native media and CUDA pending)
exit /b 0
