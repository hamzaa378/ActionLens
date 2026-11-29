@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if not exist "reports\v190\head_failure_diagnostics.html" (
 echo Dashboard not found. First run RUN_111 and RUN_112.
 exit /b 2
)
start "" "reports\v190\head_failure_diagnostics.html"
exit /b 0
