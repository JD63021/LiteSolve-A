# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive native setup. Existing users can add just the desktop viewer."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

import repair_cpu
import cuda_setup
from lite_runtime import paraview_executable
from nodals_gui.cad_engine import discover as freecad_command
from build import toolchain

# Kitware x64 desktop MSI. Release hash from Microsoft's manifest:
# https://github.com/microsoft/winget-pkgs/blob/master/manifests/k/Kitware/ParaView/6.1.1/Kitware.ParaView.installer.yaml
PV_URL = 'https://www.paraview.org/paraview-downloads/download.php?submit=Download&version=v6.1&type=binary&os=Windows&downloadFile=ParaView-6.1.1-Windows-Python3.12-msvc2017-AMD64.msi'
PV_FILE = PV_URL.rsplit('=',1)[1]
PV_SHA256 = '9cdc653d839ebdd14903dd11a473018d722185eef091569454170c5bab876d6d'
PV_PAGE = 'https://www.paraview.org/download/'


def get_viewer(folder):
    """Stream the installer and verify its contents before opening it."""
    target=folder/PV_FILE
    for src in (Path.home()/'Downloads'/PV_FILE,repair_cpu.ROOT/PV_FILE,None):
        if src and not src.is_file():
            continue
        if src:
            print('Checking',src)
            stream=src.open('rb')
        else:
            print('Downloading the Windows x64 desktop installer from ParaView.')
            stream=urllib.request.urlopen(PV_URL,timeout=120)
        digest=hashlib.sha256()
        total=0
        with stream, target.open('wb') as dest:
            while True:
                chunk=stream.read(1024*1024)
                if not chunk:break
                total+=len(chunk)
                if total>2*1024**3:
                    raise ValueError('Unexpected file size. Download stopped.')
                digest.update(chunk)
                dest.write(chunk)
                if not src and total%(32*1024**2)==0:
                    print('Received',total//1024**2,'MiB')
        if digest.hexdigest()==PV_SHA256:
            return target
        target.unlink()
    raise ValueError('Unexpected ParaView download. The installer was not opened.')


def install_viewer(standalone=False):
    existing=paraview_executable()
    if existing:
        print('ParaView found',existing)
        return 0
    if not standalone and input('Install ParaView 6.1.1 for viewing meshes and results? [Y/n] ').strip().lower() not in ('','y','yes'):
        print('Skipped ParaView. Use Install-ParaView.cmd to add it later.')
        return 0
    try:
        with tempfile.TemporaryDirectory(prefix='LiteSolve-Viewer-',ignore_cleanup_errors=True) as tmp:
            installer=get_viewer(Path(tmp))
            print('ParaView installer checksum verified.')
            repair_cpu.open_installer(installer)
    except Exception as err:
        print('Could not finish ParaView installation.',err)
        print('Manual download',PV_PAGE)
        return 1
    path=paraview_executable()
    if path:
        print('ParaView ready',path)
    else:
        print('ParaView was not found in standard locations. For a custom folder, select paraview.exe in LiteSolve-A.')
        return 1
    return 0


def install_cad():
    path=freecad_command()
    if path:
        print('FreeCAD command found',path)
        return True
    print('FreeCAD is optional for the Stepwise geometry editor. STEP imports and benchmarks work without it.')
    winget=shutil.which('winget.exe')
    if winget and cuda_setup.yes('Install FreeCAD via WinGet for creating geometry?'):
        subprocess.run([winget,'install','--id','FreeCAD.FreeCAD','--exact','--source','winget'],check=True)
        path=freecad_command()
        if path:
            print('FreeCAD command found',path)
            return True
    elif not winget and cuda_setup.yes('Open the official FreeCAD download page?'):
        import webbrowser
        webbrowser.open('https://www.freecad.org/downloads.php')
    print('To use an existing copy, locate FreeCADCmd.exe in the editor under FreeCAD...')
    return False


def ensure_cpp():
    try:
        toolchain()
        return
    except (RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        print('C++ build tools check failed.',exc)
    installer=Path(os.environ.get('ProgramFiles(x86)',''))/'Microsoft Visual Studio/Installer/vs_installer.exe'
    if installer.is_file() and cuda_setup.yes('Open Visual Studio Installer to add Desktop development with C++ and a Windows SDK?'):
        subprocess.Popen([str(installer)])
        input('Press Enter after installing the Visual Studio 2022 C++ workload and SDK. ')
        toolchain()
        return
    winget=shutil.which('winget.exe')
    if winget and input('Install Microsoft Visual Studio 2022 Build Tools with C++ and Windows SDK using WinGet? [y/N] ').strip().lower() in ('y','yes'):
        cmd=[winget,'install','--id','Microsoft.VisualStudio.2022.BuildTools','--exact','--source','winget',
             '--override','--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended']
        subprocess.run(cmd,check=True)
        toolchain()
        return
    if not winget and cuda_setup.yes('Open the Microsoft Visual Studio 2022 Build Tools download?'):
        import webbrowser
        webbrowser.open('https://aka.ms/vs/17/release/vs_BuildTools.exe')
        print('Choose Desktop development with C++ and include the Windows SDK.')
        input('Press Enter after setup completes. ')
        toolchain()
        return
    raise RuntimeError('Install Visual Studio 2022 Build Tools with Desktop development with C++ and a Windows SDK, then rerun Setup-Windows.cmd.')


def shortcuts():
    from win32com.client import Dispatch
    folder=repair_cpu.ROOT
    shell=Dispatch('WScript.Shell')
    def save(path,name,icon):
        link=shell.CreateShortcut(str(path))
        link.TargetPath=str(folder/name)
        link.WorkingDirectory=str(folder)
        link.IconLocation=str(folder/'windows'/icon)+',0'
        link.Save()
    save(folder/'Install or repair LiteSolve-A.lnk','Setup-Windows.cmd','Install-LiteSolve-A.ico')
    if cuda_setup.yes('Create a LiteSolve-A desktop shortcut for this user?'):
        from win32com.shell import shell as win_shell, shellcon
        desktop=Path(win_shell.SHGetFolderPath(0,shellcon.CSIDL_DESKTOPDIRECTORY,None,0))
        target=desktop/'LiteSolve-A.lnk'
        if not target.exists() or cuda_setup.yes('Update the existing LiteSolve-A desktop shortcut?'):
            save(target,'LiteSolve-A.exe','LiteSolve-A.ico')


def optional(label,action):
    try:
        return action()
    except Exception as err:
        print(label,'incomplete.',err,flush=True)
        if label=='CPU setup':
            print('Microsoft MPI installers',repair_cpu.PAGE)
        return False


def main():
    if sys.platform!='win32' or sys.maxsize<=2**32:
        raise RuntimeError('Use native x64 Windows Python.')
    if sys.argv[1:]==['--paraview']:
        return install_viewer(standalone=True)
    if sys.argv[1:]==['--freecad']:
        return 0 if install_cad() else 1
    ensure_cpp()
    print('Visual Studio C++ tools and Windows SDK found.')
    if sys.argv[1:]==['--gpu']:
        return 0 if cuda_setup.ensure_gpu(required=True) else 1
    if sys.argv[1:]==['--cpu']:
        return repair_cpu.repair()
    if sys.argv[1:]:
        raise ValueError('Unknown setup option.')
    print('\n[1/4] CPU solver and Microsoft MPI')
    cpu=optional('CPU setup',lambda: repair_cpu.repair()==0)
    if not cpu:
        print('CPU unavailable. Rerun Repair-CPU.cmd after installing the missing components.')
    print('\n[2/4] NVIDIA driver, CUDA Toolkit and compiler')
    gpu=optional('NVIDIA setup',cuda_setup.ensure_gpu)
    if gpu:
        print('PERF13 and PERF10 will build on first use. To prebuild, use Build-GPU.cmd and Build-PERF10.cmd.')
    else:
        print('CUDA tools unavailable. Run Repair-GPU.cmd later if needed.')
    print('\n[3/4] ParaView desktop viewer')
    viewer=optional('ParaView',lambda: install_viewer()==0)
    if not viewer:
        print('ParaView is optional. Retry using Install-ParaView.cmd.')
    print('\n[4/4] FreeCAD geometry editor')
    optional('FreeCAD',install_cad)
    if not cpu and gpu:
        subprocess.run([sys.executable,'-X','utf8','-u',str(repair_cpu.ROOT/'windows/setup_native.py'),
                        '--launcher-only'],cwd=repair_cpu.ROOT,check=True)
    print('\nCPU solver', 'ready' if cpu else 'unavailable',
          '| CUDA toolchain', 'ready' if gpu else 'unavailable')
    if not (cpu or gpu):
        print('No solver ready. Complete CPU or GPU setup and try again.')
        return 1
    if not cpu:
        print('Select GPU PERF13 SIMPLE or GPU PERF10 in the benchmark menu.')
    optional('Shortcuts',shortcuts)
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (Exception,KeyboardInterrupt) as err:
        print('Setup interrupted.',err)
        sys.exit(1)
