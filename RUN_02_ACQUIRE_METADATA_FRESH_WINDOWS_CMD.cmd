@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2

where git >nul 2>&1
if errorlevel 1 (
  echo ERROR: Git for Windows is required to clone official metadata sources.
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\acquire_metadata.py
exit /b %ERRORLEVEL%
