@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
echo This produces a NEW captioned video. Original v0.9 source and highlight are protected.
echo Labels are EPIC model-predicted ACTION and NOUN classes. NOT bounding boxes.
set "APPROVAL="
set /p "APPROVAL=Type LABELS to create the separate captioned MP4: "
if /I not "%APPROVAL%"=="LABELS" (
  echo Canceled: explicit user approval required.
  exit /b 3
)
"%ACTIONLENS_PY_EXE%" scripts\render_labeled_highlights_v100.py --video-id P01_11
exit /b %errorlevel%
