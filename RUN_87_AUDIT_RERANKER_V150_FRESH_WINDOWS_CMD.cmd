@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if "%~1"=="" (
  echo USAGE: RUN_87_AUDIT_RERANKER_V150_FRESH_WINDOWS_CMD.cmd "datasets\manifests\actionlens_v150_locked_protocol.json"
  exit /b 2
)
if not exist "%~1" exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\learned_reranker_v150.py --mode audit --manifest "%~1"
exit /b %errorlevel%
