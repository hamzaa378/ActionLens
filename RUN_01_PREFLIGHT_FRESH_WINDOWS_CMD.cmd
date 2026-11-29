@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2

echo.
echo ==== ActionLens v0.4.0 foundation preflight ====
where git >nul 2>&1
if errorlevel 1 (
  echo GIT: MISSING - install Git for Windows before metadata acquisition.
) else (
  echo GIT: AVAILABLE
  git --version
)
where ffprobe >nul 2>&1
if errorlevel 1 (echo FFPROBE: OPTIONAL MISSING) else (echo FFPROBE: AVAILABLE)
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
echo PREFLIGHT_FOUNDATION: PASS (does not prove Windows dataset availability)
exit /b 0
