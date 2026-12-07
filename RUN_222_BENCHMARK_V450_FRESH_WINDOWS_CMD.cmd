@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" "scripts\research_v450.py" --mode benchmark
if errorlevel 1 exit /b 2
echo V450_BENCHMARK_COMPLETE
exit /b 0
