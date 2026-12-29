# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive Windows repair for a LiteSolve-A installation that already has Python."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
import lite_runtime as rt

# Microsoft v10.1.3, 10.1.12498.52. Source for URLs and release hashes:
# https://github.com/microsoft/vcpkg/blob/master/ports/msmpi/portfile.cmake
PAGE = 'https://www.microsoft.com/en-us/download/details.aspx?id=105289'
BASE = 'https://download.microsoft.com/download/7/2/7/72731ebb-b63c-4170-ade7-836966263a8f/'
RUNTIME = 'msmpisetup.exe'
SDK = 'msmpisdk.msi'
DIGEST = {
    RUNTIME: 'd09862be9fec0fe5377e2c472dd8c9aff9fbc2db7f2c1f4880a59ed64d51339bdfe3cd70af0f3443ba864bfedf42d684c943ba8c805774816c7760f70749d0f0',
    SDK: '5083f186b463895e804ae73bb36a16f7d5706340a6dc929c0c511b510ad80bd89d97bdde58d2dd836ebab032258c262f0601a9950f9f26f7c05f9b9ea0073cd0',
}


def runtime_dll():
    # Test in a separate process so that a repair can replace the DLL.
    cmd = 'import ctypes; ctypes.WinDLL("msmpi.dll")'
    return subprocess.run([sys.executable,'-I','-c',cmd],stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def inspect_mpi():
    launcher=rt.mpi_executable()
    dll=runtime_dll()
    inc,lib=rt.mpi_sdk_paths()
    print('  MPI launcher      ', launcher or 'missing')
    print('  x64 msmpi.dll     ', 'loads' if dll else 'missing or cannot load')
    print('  SDK mpi.h         ', inc/'mpi.h' if inc else 'missing')
    print('  SDK x64 msmpi.lib ', lib or 'missing')
    needed=[]
    if not launcher or not dll:
        needed.append(RUNTIME)
    if not inc or not lib:
        needed.append(SDK)
    return needed


def installer(name,folder):
    # Use only the pinned release, even if a local file has the expected name.
    limit=16*1024*1024
    for source in (Path.home()/'Downloads'/name, ROOT/name):
        if source.is_file() and source.stat().st_size<=limit:
            data=source.read_bytes()
            if hashlib.sha512(data).hexdigest()==DIGEST[name]:
                print('Using verified local copy',source)
                break
    else:
        print('Downloading',BASE+name)
        with urllib.request.urlopen(BASE+name,timeout=60) as response:
            data=response.read(limit+1)
    if len(data)>limit or hashlib.sha512(data).hexdigest()!=DIGEST[name]:
        raise RuntimeError('Unexpected download for '+name+'. No installer opened for this file.')
    target=folder/name
    target.write_bytes(data)
    return target


def open_installer(path):
    import win32process
    import win32event
    from win32com.shell import shell, shellcon
    print('Complete the installer. If it offers maintenance, choose Repair.')
    if path.suffix=='.msi':
        exe=Path(os.environ['SystemRoot'])/'System32'/'msiexec.exe'
        args=subprocess.list2cmdline(['/i',str(path)])
    else:
        exe=path
        args=''
    info=shell.ShellExecuteEx(fMask=shellcon.SEE_MASK_NOCLOSEPROCESS,
                              lpFile=str(exe),lpParameters=args,lpDirectory=str(path.parent),
                              nShow=1)
    handle=info.get('hProcess')
    if not handle:
        input('Press Enter after the installer finishes. ')
        return
    try:
        win32event.WaitForSingleObject(handle,win32event.INFINITE)
        result=win32process.GetExitCodeProcess(handle)
    finally:
        handle.Close()
    if result in (3010,1641):
        raise RuntimeError('Windows requested a restart. Restart and run Setup-Windows.cmd again.')
    if result:
        raise RuntimeError(f'{path.name} returned {result}. Check the installer message.')


def repair():
    print('Checking Microsoft MPI for LiteSolve-A. No CFD run will start.')
    needed=inspect_mpi()
    if needed:
        print('Missing or incomplete components:',', '.join(needed))
        print('Microsoft MPI 10.1.3 installers will be checked against Microsoft vcpkg release hashes.')
        print('A matching local file in Downloads will be reused. Otherwise the file comes from download.microsoft.com.')
        if input('Get and open the listed installers now? [y/N] ').strip().lower() not in ('y','yes'):
            print('No installation requested. Manual download:',PAGE)
            return 1
        with tempfile.TemporaryDirectory(prefix='LiteSolve-MPI-',ignore_cleanup_errors=True) as temp:
            for name in needed:
                open_installer(installer(name,Path(temp)))
        missing=inspect_mpi()
        if missing:
            raise RuntimeError('Still missing after setup: '+', '.join(missing)+'. Restart Windows and run Repair-CPU.cmd again.')
    print('Checking the native launcher and building the CPU worker.')
    result=subprocess.run([sys.executable,'-X','utf8','-u',str(ROOT/'windows/setup_native.py')],cwd=ROOT)
    if result.returncode:
        print('Build failed. See',ROOT/'windows-setup.log')
        return 1
    print('CPU READY. Open LiteSolve-A.cmd and retry the CPU benchmark.')
    return 0


if __name__=='__main__':
    if sys.platform!='win32' or sys.maxsize<=2**32:
        raise SystemExit('Use native Windows with x64 Python.')
    try:
        sys.exit(repair())
    except (Exception,KeyboardInterrupt) as err:
        print('Repair incomplete.',err)
        print('Manual Microsoft download:',PAGE)
        sys.exit(1)
