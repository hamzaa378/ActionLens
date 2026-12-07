@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v290_second_cache.py" -q
if errorlevel 1 exit /b 2
call "RUN_149_VERIFY_V280_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V290_SOURCE_GATE: PASS (second cache and train annotation coverage; CUDA pending)
exit /b 0
