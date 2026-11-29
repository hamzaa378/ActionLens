@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Review reports\v160\training_cohort_draft.json BEFORE locking the train-only cohort.
echo The lock is immutable; no participant/video can be reselected silently.
set /p "ACK=Type LOCK to freeze cohort IDs before model predictions: "
if /I not "%ACK%"=="LOCK" exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\training_data_v160.py --mode lock --authorize LOCK
exit /b %errorlevel%
