@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2

echo.
echo WARNING: This can download large original EPIC videos from external sources.
echo Your source rights, disk space and network connectivity are your responsibility.
echo.
set /p "CONFIRM=Type DOWNLOAD to perform the optional media acquisition: "
if /I not "%CONFIRM%"=="DOWNLOAD" (
  echo ABORTED: no media requested.
  exit /b 1
)
"%ACTIONLENS_PY_EXE%" scripts\download_epic_pilot.py --execute
exit /b %ERRORLEVEL%
