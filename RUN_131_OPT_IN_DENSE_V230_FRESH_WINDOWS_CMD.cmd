@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if not "%~1"=="P02" if not "%~1"=="P03" if not "%~1"=="P04" exit /b 2
if not "%~2"=="1" if not "%~2"=="0.5" exit /b 2
echo One full-video dense CUDA experiment. Shared anchors reused. No training or promotion.
set "AUTH="
set /p AUTH=Type DENSE to authorize: 
if not "%AUTH%"=="DENSE" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\dense_localization_v230.py --mode run --participant %1 --stride %2 --authorize DENSE
exit /b %errorlevel%
