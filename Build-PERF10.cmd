@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Install the main LiteSolve-A Windows package first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u windows\dependencies.py --gpu
if errorlevel 1 (
  echo GPU tools incomplete. Run Repair-GPU.cmd for help.
  pause
  exit /b 1
)
echo Building PERF10 for NVIDIA GPU 0. Output goes to windows-perf10.log.
".venv\Scripts\python.exe" -u windows\build_perf10.py --gpu 0 --check-fgmres >windows-perf10.log 2>&1
if errorlevel 1 (
  type windows-perf10.log
  findstr /i /c:" error:" /c:" error " /c:"fatal error" windows-perf10.log
  echo PERF10 build incomplete. See windows-perf10.log.
  pause
  exit /b 1
)
type windows-perf10.log
echo Ready. Choose GPU PERF10 SIMPLE or GPU PERF10 FGMRES + SIMPLE in LiteSolve-A.
pause
