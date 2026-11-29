@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
REM Pass an optional full or relative path to the input video as argument one.
"%ACTIONLENS_PY_EXE%" "scripts\preview_summary.py" %*
exit /b %ERRORLEVEL%
