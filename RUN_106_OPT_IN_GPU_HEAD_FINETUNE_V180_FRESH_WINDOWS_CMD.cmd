@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo HEAD-ONLY training on locked P02/P03/P04 official-train clips, no dev labels.
echo Requires NVIDIA CUDA GPU and the pinned strict TSM checkpoint.
echo This may take significant GPU time and stores SEPARATE candidate weights.
set /p "PERMISSION=Type FIT to authorize one-shot native GPU training: "
if not "%PERMISSION%"=="FIT" (
  echo V180_MODEL_IMPROVEMENT_BLOCKED: Explicit FIT authorization required
  exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\tsm_model_improvement_v180.py --mode fit --authorize FIT
exit /b %errorlevel%
