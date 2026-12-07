@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v480_*.py" -q
if errorlevel 1 exit /b 2
echo V480_FOCUSED_GATE: PASS - not cumulative verification
exit /b 0
