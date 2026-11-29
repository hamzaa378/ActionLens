@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
where git >nul 2>&1
if errorlevel 1 (
  echo ERROR: Git not found on PATH.
  echo Run: winget install --id Git.Git --exact --source winget --scope user
  echo Then close and reopen the terminal.
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\auto_prepare_datasets.py
exit /b %ERRORLEVEL%
