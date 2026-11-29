@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2

"%ACTIONLENS_PY_EXE%" scripts\audit_datasets.py
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" scripts\inventory_fpvsum.py
exit /b %ERRORLEVEL%
