@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
if not exist ".venv\Scripts\python.exe" (
  echo V500B_BLOCKED: existing main Python missing. No automatic environment changes.
  exit /b 2
)
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
".venv\Scripts\python.exe" -m unittest discover -s tests -p "test_v500b_*.py" -q
if errorlevel 1 exit /b 2
echo V500B_FOCUSED_GATE: PASS - not cumulative verification
exit /b 0
