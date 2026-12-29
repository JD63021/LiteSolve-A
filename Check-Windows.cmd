@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup-Windows.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u windows\setup_native.py --check
if errorlevel 1 (
  echo Check failed. See windows-check.log.
  pause
  exit /b 1
)
echo Checks passed.
pause
