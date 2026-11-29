@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist "reports\v350\stageB\review.html" exit /b 2
if not exist "reports\v350\stageB\local_timeline.html" exit /b 2
start "" "%CD%\reports\v350\stageB\review.html"
start "" "%CD%\reports\v350\stageB\local_timeline.html"
exit /b 0
