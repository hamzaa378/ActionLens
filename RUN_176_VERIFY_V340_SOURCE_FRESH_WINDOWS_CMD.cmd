@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v340_spatial.py" -q
if errorlevel 1 exit /b 2
call "RUN_173_VERIFY_V330_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V340_SOURCE_GATE: PASS (spatial recognition; native CUDA pending)
exit /b 0
