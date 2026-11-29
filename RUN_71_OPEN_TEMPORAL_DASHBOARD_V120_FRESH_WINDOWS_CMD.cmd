@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if not exist "reports\v120\P01_11_temporal_experiment_dashboard.html" (
  echo Missing v0.12 HTML. First run RUN_67 or RUN_68.
  exit /b 2
)
start "" "reports\v120\P01_11_temporal_experiment_dashboard.html"
exit /b 0
