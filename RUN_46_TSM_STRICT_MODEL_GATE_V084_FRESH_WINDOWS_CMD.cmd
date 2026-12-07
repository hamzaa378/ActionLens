@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo ActionLens v0.8.4: verify official TSM with weights_only=True and strict=True.
echo This gate does not perform video inference or modify model weights.
set /p CONFIRM=Type MODEL to authorize import of pinned official research source: 
if /I not "%CONFIRM%"=="MODEL" (echo Cancelled. & exit /b 2)
"%ACTIONLENS_PY_EXE%" scripts\verify_tsm_strict_v084.py
exit /b %errorlevel%
