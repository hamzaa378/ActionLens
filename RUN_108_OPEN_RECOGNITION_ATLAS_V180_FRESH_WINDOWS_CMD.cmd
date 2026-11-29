@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if not exist "reports\v180\recognition_error_dashboard.html" (
 echo V180_MODEL_IMPROVEMENT_BLOCKED: Generate the atlas and training plan first
 exit /b 2
)
start "" "reports\v180\recognition_error_dashboard.html"
exit /b 0
