@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if not exist "configs\v120_heldout_manifest.json" (
  echo NO HELDOUT MANIFEST. Copy configs\v120_heldout_manifest.example.json to
  echo configs\v120_heldout_manifest.json and fill verified source participant IDs.
  echo This step is intentionally blocked until 5 new participant videos are ready.
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\heldout_batch_v120.py --manifest "configs\v120_heldout_manifest.json"
exit /b %errorlevel%
