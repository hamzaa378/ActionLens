@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\preflight_full_epic_v090.py
if errorlevel 1 exit /b 2
echo Next: FULL official EPIC TSM inference. This can be interrupted and resumed.
call "RUN_37_EPIC_TSM_FULL_VIDEO_FRESH_WINDOWS_CMD.cmd"
exit /b %errorlevel%
