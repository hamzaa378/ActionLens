@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if "%~1"=="" exit /b 2
if "%~2"=="" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\semantic_summary_v380.py --mode preview --video "%~1" --policy "%~2"
exit /b %errorlevel%
