@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v180_model_improvement.py" -q
if errorlevel 1 exit /b 2
call "RUN_102_VERIFY_V180_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V181_WINDOWS_PATH_HOTFIX: PASS (native path components; original TSM unchanged)
exit /b 0
