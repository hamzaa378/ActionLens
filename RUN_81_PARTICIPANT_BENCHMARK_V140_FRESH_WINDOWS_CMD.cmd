@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if "%~1"=="" (
  echo Usage: RUN_81_PARTICIPANT_BENCHMARK_V140_FRESH_WINDOWS_CMD.cmd path_to_predeclared_manifest.json
  echo Requires 5 NEW video IDs from 5 participant groups, locked predictions and training IDs.
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\independent_benchmark_v140.py --manifest "%~1"
exit /b %errorlevel%
