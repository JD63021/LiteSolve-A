@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
set "QT_QPA_PLATFORM=windows"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup-Windows.cmd first.
  pause
  exit /b 1
)
cd app
"..\.venv\Scripts\python.exe" -u -X utf8 -m nodals_gui
if errorlevel 1 (
  pause
  exit /b 1
)
