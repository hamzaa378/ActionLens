@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Requires COMPLETE full-video R3D18 predictions; original video will remain unchanged.
echo This produces GENERIC Kinetics preview, NOT EPIC verb/noun model predictions.
set /p "ACCEPT=Type RENDER to encode a new 15 percent video preview: "
if /I not "%ACCEPT%"=="RENDER" (echo CANCELLED & exit /b 3)
"%ACTIONLENS_PY_EXE%" scripts\run_generic_preview_v060.py --export-video %*
exit /b %errorlevel%
