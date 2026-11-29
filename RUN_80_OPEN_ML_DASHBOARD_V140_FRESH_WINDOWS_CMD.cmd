@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if not exist "reports\v140\P01_11_ml_performance_dashboard.html" (
  echo Missing dashboard: first run RUN_77 ^(and optionally RUN_78^).
  exit /b 2
)
start "ActionLens ML performance" "reports\v140\P01_11_ml_performance_dashboard.html"
exit /b 0
