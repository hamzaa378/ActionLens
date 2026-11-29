@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest discover -s tests -p "test_v350_adaptive_spatial.py" -q
if errorlevel 1 exit /b 2
pushd research\v350_stage_a
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -m unittest -q test_audit_spatial
set "STAGEA_EXIT=%ERRORLEVEL%"
popd
if not "%STAGEA_EXIT%"=="0" exit /b 2
call "RUN_176_VERIFY_V340_SOURCE_FRESH_WINDOWS_CMD.cmd"
if errorlevel 1 exit /b 2
echo V350_SOURCE_GATE: PASS (Stage A and B source; live Stage B results pending)
exit /b 0
