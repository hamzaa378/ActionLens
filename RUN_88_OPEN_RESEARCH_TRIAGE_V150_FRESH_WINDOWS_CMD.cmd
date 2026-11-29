@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if not exist "reports\v150\P01_11_research_triage.html" (
  echo Run RUN_83_GENERATE_RESEARCH_TRIAGE_V150_FRESH_WINDOWS_CMD.cmd first.
  exit /b 2
)
start "" "reports\v150\P01_11_research_triage.html"
exit /b 0
