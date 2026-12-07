@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\ml_diagnostics_v170.py --mode review --manifest "datasets\manifests\actionlens_v150_locked_protocol.json"
exit /b %errorlevel%
