@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo This will render an original-footage EPIC model highlight MP4 at high resolution.
echo The input video and all checkpoints remain untouched.
set /p CONFIRM=Type RENDER to encode the new EPIC preview: 
if /I not "%CONFIRM%"=="RENDER" (echo Cancelled.& exit /b 2)
"%ACTIONLENS_PY_EXE%" scripts\run_epic_highlights_v090.py --render
exit /b %errorlevel%
