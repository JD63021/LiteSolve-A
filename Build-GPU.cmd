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
".venv\Scripts\python.exe" -X utf8 -u windows\dependencies.py --gpu
if errorlevel 1 (
  echo GPU tools incomplete. Run Repair-GPU.cmd for help.
  pause
  exit /b 1
)
if exist "windows-gpu.log" copy /y "windows-gpu.log" "windows-gpu-previous.log" >nul
".venv\Scripts\python.exe" -u windows\setup_native.py --gpu
if errorlevel 1 (
  ".venv\Scripts\python.exe" -X utf8 -u windows\dependencies.py --gpu
if errorlevel 1 (
  echo GPU tools incomplete. Run Repair-GPU.cmd for help.
  pause
  exit /b 1
)
if exist "windows-gpu.log" findstr /i /c:" error:" /c:" error " /c:"fatal error" "windows-gpu.log"
  echo GPU build incomplete. See windows-gpu.log.
  pause
  exit /b 1
)
echo CUDA libraries built. Choose GPU PERF13 SIMPLE in LiteSolve-A.
pause
