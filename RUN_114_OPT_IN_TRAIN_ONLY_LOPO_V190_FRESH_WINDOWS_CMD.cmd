@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
if /I not "%~1"=="P02" if /I not "%~1"=="P03" if /I not "%~1"=="P04" (
 echo Provide a TRAIN holdout ID: P02 P03 or P04
 exit /b 2
)
echo CUDA train-only experiment on P02 P03 P04. P05 and P06 MUST NOT be used for training or method selection.
echo This trains ONE fold and scores the heldout TRAIN participant, with NO model promotion.
set "AUTH="
set /p AUTH=Type LOPO to authorize this one-shot GPU experiment: 
if /I not "%AUTH%"=="LOPO" (
 echo LOPO authorization not granted.
 exit /b 2
)
"%ACTIONLENS_PY_EXE%" scripts\tsm_failure_v190.py --mode fit-lopo --heldout %1 --authorize LOPO
exit /b %errorlevel%
