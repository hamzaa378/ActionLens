@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v220_fusion_benchmark.py" -q
if errorlevel 1 exit /b 2
call "RUN_121_VERIFY_V210_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V220_SOURCE_GATE: PASS (CPU fusion diagnostics; no new GPU runs)
exit /b 0
