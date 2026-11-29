@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
set "REPORT=%CD%\reports\v110\P01_11_performance_dashboard.html"
if not exist "%REPORT%" (
  echo Model performance page is missing. Run RUN_62 or RUN_63 first.
  exit /b 2
)
start "" "%REPORT%"
exit /b 0
