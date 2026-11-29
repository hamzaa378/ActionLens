@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Reuses OFFICIAL EPIC TSM. ONE local train video, FULL coverage, resumable.
echo No validation annotations are accessed for model predictions.
set /p "ACK=Type INFER to infer ONE local training video: "
if /I not "%ACK%"=="INFER" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\training_data_v160.py --mode infer-one --authorize INFER --device auto
exit /b %errorlevel%
