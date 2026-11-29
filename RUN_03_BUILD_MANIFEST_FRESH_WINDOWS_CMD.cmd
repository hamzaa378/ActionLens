@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2

"%ACTIONLENS_PY_EXE%" scripts\build_epic_manifest.py --count 5
exit /b %ERRORLEVEL%
