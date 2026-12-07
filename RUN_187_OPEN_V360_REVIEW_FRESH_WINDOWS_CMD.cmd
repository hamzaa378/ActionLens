@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist "reports\v360\experiment\review.html" exit /b 2
start "" "%CD%\reports\v360\experiment\review.html"
exit /b 0
