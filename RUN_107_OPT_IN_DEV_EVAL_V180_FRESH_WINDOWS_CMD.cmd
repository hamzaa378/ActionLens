@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo One-shot development evaluation against P05/P06; NO fitting, selection, or promotion.
echo DEV has been reviewed before; this cannot support an independent score.
set /p "PERMISSION=Type DEV to authorize native development video inference: "
if not "%PERMISSION%"=="DEV" (
  echo V180_MODEL_IMPROVEMENT_BLOCKED: Explicit DEV authorization required
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\tsm_model_improvement_v180.py --mode dev --authorize DEV
exit /b %errorlevel%
