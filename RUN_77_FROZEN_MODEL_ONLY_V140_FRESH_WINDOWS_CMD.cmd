@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo Generate a frozen annotation-free TOP5 candidate, model score diagnostics, and HTML dashboard.
echo No official EPIC annotations will be opened. Original TSM outputs remain unchanged.
"%ACTIONLENS_PY_EXE%" scripts\advanced_statistics_v140.py --mode model-only --video-id P01_11
exit /b %errorlevel%
