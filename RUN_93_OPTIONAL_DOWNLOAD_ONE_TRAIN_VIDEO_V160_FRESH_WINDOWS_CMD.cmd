@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo One official EPIC training video may be gigabytes; check storage and data rights.
"%ACTIONLENS_PY_EXE%" scripts\training_data_v160.py --mode download-plan
if errorlevel 1 exit /b 2
set /p "ACK=Type DOWNLOAD to request exactly ONE missing original train video: "
if /I not "%ACK%"=="DOWNLOAD" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\training_data_v160.py --mode download --authorize DOWNLOAD
exit /b %errorlevel%
