@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "RUN_01_PREFLIGHT_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
call "RUN_04_AUDIT_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
call "RUN_09_LOCAL_VIDEO_INVENTORY_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo FOUNDATION_VERIFICATION: PASS (does not claim video datasets downloaded)
exit /b 0
