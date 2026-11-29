@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if "%~1"=="" (
  echo USAGE: RUN_86_SCORE_DEVELOPMENT_V150_FRESH_WINDOWS_CMD.cmd "datasets\manifests\actionlens_v150_locked_protocol.json"
  exit /b 2
)
if not exist "%~1" (
  echo Protocol manifest not found: %~1
  exit /b 2
)
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Development scores are NOT official EPIC scores or independent held-out proof.
set /p ACTIONLENS_DEV_ACK=Type DEV to authorize one frozen development evaluation: 
if /I not "%ACTIONLENS_DEV_ACK%"=="DEV" (
  echo Development scoring cancelled.
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\learned_reranker_v150.py --mode development --manifest "%~1"
exit /b %errorlevel%
