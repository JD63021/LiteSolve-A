@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup-Windows.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u windows\dependencies.py --gpu
set "result=%errorlevel%"
if "%result%"=="0" echo GPU tools ready. Build-GPU.cmd builds PERF13 and Build-PERF10.cmd builds PERF10.
pause
exit /b %result%
