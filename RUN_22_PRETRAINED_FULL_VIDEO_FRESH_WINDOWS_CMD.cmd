@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo WARNING: full P01_11 video inference can take substantial GPU/CPU time.
set /p "ACCEPT=Type FULL to run all temporal windows: "
if /I not "%ACCEPT%"=="FULL" (echo CANCELLED & exit /b 3)
"%ACTIONLENS_PY_EXE%" "scripts\run_pretrained_model.py" --max-windows 0 --device auto %*
exit /b %errorlevel%
