@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "RUN_43_TSM_STRICT_MODEL_GATE_V083_FRESH_WINDOWS_CMD.cmd"
exit /b %errorlevel%
