@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo.
echo This opts in to download official torchvision R3D-18 Kinetics400 weights (~127 MB).
echo Weights go to protected weights\torchhub. NO EPIC-trained checkpoint is implied.
set /p "ACCEPT=Type DOWNLOAD to allow model retrieval: "
if /I not "%ACCEPT%"=="DOWNLOAD" (echo CANCELLED: no download requested & exit /b 3)
"%ACTIONLENS_PY_EXE%" "scripts\prepare_r3d18_checkpoint.py" --allow-download
exit /b %errorlevel%
