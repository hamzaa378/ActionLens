@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if not "%~1"=="P02" if not "%~1"=="P03" if not "%~1"=="P04" exit /b 2
echo One full-video CUDA probability-cache experiment, no fitting or promotion.
set "AUTH="
set /p AUTH=Type ADAPT to authorize: 
if not "%AUTH%"=="ADAPT" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\adaptive_context_v210.py --mode run --participant %1 --authorize ADAPT
exit /b %errorlevel%
