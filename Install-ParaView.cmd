@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Missing LiteSolve-A environment. Run Setup-Windows.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u windows\dependencies.py --paraview
set "result=%errorlevel%"
pause
exit /b %result%
