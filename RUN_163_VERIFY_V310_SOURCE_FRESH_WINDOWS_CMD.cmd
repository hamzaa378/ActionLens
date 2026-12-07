@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v310_class_batch.py" -q
if errorlevel 1 exit /b 2
call "RUN_159_VERIFY_V300_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V310_SOURCE_GATE: PASS (class-aware acquisition; live downloads pending)
exit /b 0
