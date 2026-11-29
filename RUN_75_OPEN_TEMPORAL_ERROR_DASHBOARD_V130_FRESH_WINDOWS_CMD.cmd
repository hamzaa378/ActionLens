@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
set "WEBPAGE=%CD%\reports\v130\P01_11_temporal_error_review.html"
if not exist "%WEBPAGE%" (
  echo Missing dashboard. Run RUN_73 first.
  exit /b 2
)
start "" "%WEBPAGE%"
exit /b %errorlevel%
