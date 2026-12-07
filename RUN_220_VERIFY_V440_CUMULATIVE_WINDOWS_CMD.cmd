@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -q
if errorlevel 1 exit /b 2
echo V440_CUMULATIVE_UNITTEST_GATE: PASS
exit /b 0
