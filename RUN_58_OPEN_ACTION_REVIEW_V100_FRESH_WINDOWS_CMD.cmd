@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
set "REPORT=%CD%\outputs\v100_object_labels\P01_11_action_review.html"
if not exist "%REPORT%" (
  echo Review page not found. Run RUN_57 first.
  exit /b 2
)
start "" "%REPORT%"
exit /b 0
