@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo This will clone official EPIC-KITCHENS TSN/TRN/TSM research source into protected tools\.
echo This will NOT modify your ActionLens venv, install legacy dependencies, or load a checkpoint.
set /p "ACCEPT=Type CLONE to proceed: "
if /I not "%ACCEPT%"=="CLONE" (echo CANCELLED & exit /b 3)
"%ACTIONLENS_PY_EXE%" scripts\prepare_epic_official_v060.py --clone-source
exit /b %errorlevel%
