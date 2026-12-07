@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
set "BROWSER_FOLDER=%~1"
if not defined BROWSER_FOLDER set "BROWSER_FOLDER=%USERPROFILE%\Downloads"
"%ACTIONLENS_PY_EXE%" scripts\second_batch_v280.py --mode import --browser-folder "%BROWSER_FOLDER%"
exit /b %errorlevel%
