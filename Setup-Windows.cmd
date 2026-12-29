@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "QT_QPA_PLATFORM=windows"
echo LiteSolve-A  -  Native Windows x64 setup
echo Uses an isolated environment in the extracted folder.
if not exist ".venv" goto detect_python
".venv\Scripts\python.exe" -c "import sys;sys.exit(not (sys.maxsize>2**32 and (3,11)<=sys.version_info[:2]<=(3,13) and sys.prefix!=sys.base_prefix))" >nul 2>&1
if not errorlevel 1 goto packages
choice /c YN /n /m "The local Python environment is broken or incompatible. Preserve it and create a fresh one? [Y/N] "
if errorlevel 2 goto failed
if not errorlevel 1 goto failed
ren ".venv" ".venv-backup-%RANDOM%-%RANDOM%"
if errorlevel 1 goto failed
:detect_python
for %%V in (3.12 3.11 3.13) do (
  py -%%V -c "import sys;sys.exit(sys.maxsize<2**32)" >nul 2>&1
  if not errorlevel 1 (
    py -%%V -m venv ".venv"
    if errorlevel 1 goto failed
    goto packages
  )
)
python -c "import sys;sys.exit(not (sys.maxsize>2**32 and (3,11)<=sys.version_info[:2]<=(3,13)))" >nul 2>&1
if errorlevel 1 goto python_needed
python -m venv ".venv"
if errorlevel 1 goto failed
:packages
set "PY=.venv\Scripts\python.exe"
"%PY%" -X utf8 -u windows\welcome.py
if errorlevel 3 goto failed
if errorlevel 2 exit /b 2
if errorlevel 1 goto failed
"%PY%" -X utf8 -u windows\dependencies.py
if errorlevel 1 goto failed
echo Ready. Double-click LiteSolve-A.exe or LiteSolve-A.cmd.
echo To add or check NVIDIA support later, run Repair-GPU.cmd.
pause
exit /b 0
:python_needed
if defined LITESOLVE_PY_ATTEMPT goto python_manual
where winget.exe >nul 2>&1
if errorlevel 1 goto python_manual
choice /c YN /n /m "Install Python 3.12 x64 using WinGet? [Y/N] "
if errorlevel 2 goto failed
if not errorlevel 1 goto python_manual
winget install --id Python.Python.3.12 --exact --source winget --architecture x64 --interactive
if errorlevel 1 goto python_manual
set "LITESOLVE_PY_ATTEMPT=1"
set "PATH=%LocalAppData%\Programs\Python\Launcher;%LocalAppData%\Programs\Python\Python312;%PATH%"
goto detect_python
:python_manual
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/
choice /c YN /n /m "Open the official Python installers page? [Y/N] "
if errorlevel 2 goto failed
if errorlevel 1 start "" "https://www.python.org/downloads/windows/"
echo If you just installed Python, reopen Setup-Windows.cmd.
:failed
echo Setup incomplete. See the message above and START-HERE.txt.
echo Once Python packages are installed, LiteSolve-A.cmd can open the GUI for inspection.
pause
exit /b 1
