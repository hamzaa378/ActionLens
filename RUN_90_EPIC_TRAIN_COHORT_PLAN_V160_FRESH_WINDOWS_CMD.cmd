@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\training_data_v160.py --mode catalog
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\training_data_v160.py --mode plan
exit /b %errorlevel%
