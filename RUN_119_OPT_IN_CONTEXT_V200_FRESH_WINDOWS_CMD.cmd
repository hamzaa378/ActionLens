@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if /I not "%~1"=="P02" if /I not "%~1"=="P03" if /I not "%~1"=="P04" (
 echo Provide P02 P03 or P04
 exit /b 2
)
echo Original TSM CUDA replay and three context lengths. No training or checkpoint updates.
set "AUTH="
set /p AUTH=Type CONTEXT to authorize one full-video context experiment: 
if /I not "%AUTH%"=="CONTEXT" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\temporal_context_v200.py --mode run --participant %1 --authorize CONTEXT
exit /b %errorlevel%
