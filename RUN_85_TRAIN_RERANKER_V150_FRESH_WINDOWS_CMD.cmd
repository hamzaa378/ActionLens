@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if "%~1"=="" (
  echo USAGE: RUN_85_TRAIN_RERANKER_V150_FRESH_WINDOWS_CMD.cmd "datasets\manifests\actionlens_v150_locked_protocol.json"
  echo Do not train on the repeatedly inspected P01_11 or validation annotations.
  exit /b 2
)
if not exist "%~1" (
  echo Protocol manifest not found: %~1
  exit /b 2
)
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo This trains a new JSON top-five reranker and correctness calibrator ONLY from official EPIC_100_train annotations.
echo Both train and development video predictions must be present and declared participant-disjoint.
echo No pretrained model weights or video highlights will be modified.
set /p ACTIONLENS_TRAIN_ACK=Type TRAIN to authorize training from the frozen manifest: 
if /I not "%ACTIONLENS_TRAIN_ACK%"=="TRAIN" (
  echo Training cancelled.
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\learned_reranker_v150.py --mode train --manifest "%~1"
exit /b %errorlevel%
