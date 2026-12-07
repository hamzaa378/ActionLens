@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo ActionLens v0.8.3: restricted checkpoint, pinned original research code, exact strict state load.
echo No video inference, external downloads, or changes to weights will occur in this gate.
set /p CONFIRM=Type MODEL to authorize import of the pinned official research model: 
if /I not "%CONFIRM%"=="MODEL" (echo Cancelled. & exit /b 2)
"%ACTIONLENS_PY_EXE%" scripts\verify_tsm_strict_v083.py
exit /b %errorlevel%
