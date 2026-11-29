@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo RENDER will encode a new high-resolution MP4. The P01_11 source is unchanged.
echo This is a GENERIC KINETICS preview, not an EPIC-100 trained-model result.
set /p "AGREE=Type RENDER to proceed: "
if /I not "%AGREE%"=="RENDER" (echo CANCELLED & exit /b 3)
"%ACTIONLENS_PY_EXE%" scripts\run_diverse_preview_v070.py --export-video
exit /b %errorlevel%
