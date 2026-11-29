@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v190_head_failure.py" -q
if errorlevel 1 exit /b 2
call "RUN_109_VERIFY_V181_WINDOWS_HOTFIX_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V190_SOURCE_GATE: PASS (native head failure diagnostics and train-only conservative LOPO; original model unchanged)
exit /b 0
