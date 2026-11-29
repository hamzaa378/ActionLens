@echo off
REM Called with cwd=permanent project root. Deliberately NO setlocal:
REM ACTIONLENS_PY_EXE must survive return to the caller.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,16)" >nul 2>&1
  if errorlevel 1 (
    echo ERROR: Existing .venv is broken or uses an unsupported Python version.
    echo It was NOT deleted. See docs\WINDOWS_TROUBLESHOOTING.md for safe recovery.
    exit /b 2
  )
  goto found
)
where py >nul 2>&1
if not errorlevel 1 (
  for %%V in (3.11 3.12 3.13 3.14 3.10 3.15) do (
    py -%%V -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,16)" >nul 2>&1
    if not errorlevel 1 (
      echo PYTHON_FOUND: py -%%V
      py -%%V -m venv ".venv"
      if errorlevel 1 exit /b 2
      goto found
    )
  )
)
where python >nul 2>&1
if not errorlevel 1 (
  python -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,16)" >nul 2>&1
  if not errorlevel 1 (
    echo PYTHON_FOUND: python
    python -m venv ".venv"
    if errorlevel 1 exit /b 2
    goto found
  )
)
where python3 >nul 2>&1
if not errorlevel 1 (
  python3 -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,16)" >nul 2>&1
  if not errorlevel 1 (
    echo PYTHON_FOUND: python3
    python3 -m venv ".venv"
    if errorlevel 1 exit /b 2
    goto found
  )
)
echo ERROR: Compatible Python 3.10-3.15 not found.
echo Run: py -0p
echo Optional: winget install --id Python.Python.3.11 --exact --source winget --scope user
echo Then close/reopen PowerShell and rerun this command.
exit /b 2
:found
set "ACTIONLENS_PY_EXE=%CD%\.venv\Scripts\python.exe"
"%ACTIONLENS_PY_EXE%" --version
if errorlevel 1 exit /b 2
echo PYTHON_ENV: READY path=%ACTIONLENS_PY_EXE%
exit /b 0
