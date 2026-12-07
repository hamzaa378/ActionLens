@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 exit /b 2
call "TOOLS_ENSURE_PYTHON_WINDOWS.cmd"
if errorlevel 1 exit /b 2
"%ACTIONLENS_PY_EXE%" -c "from pathlib import Path; import webbrowser,sys; files=sorted(Path('reports/v170').glob('development_review_*.html')); sys.exit(2) if not files else webbrowser.open(files[-1].resolve().as_uri())"
exit /b %errorlevel%
