# SPDX-License-Identifier: GPL-3.0-or-later
"""Small platform boundary shared by the two native benchmark backends."""
import contextlib
import os
from pathlib import Path
import sys
import time

WINDOWS = sys.platform == "win32"
ROOT = Path(__file__).resolve().parent.parent



def publish_file(src, dest):
    # A live reader may hold the previous checkpoint open briefly on Windows.
    deadline = time.monotonic() + 15
    while True:
        try:
            return Path(src).replace(dest)
        except PermissionError:
            if not WINDOWS or time.monotonic() >= deadline:
                raise
            time.sleep(.08)


@contextlib.contextmanager
def build_lock(path):
    with Path(path).open('a+b') as handle:
        if WINDOWS:
            import msvcrt
            if not handle.tell():
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            until = time.monotonic() + 1200
            while True:
                try:
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError as exc:
                    if time.monotonic() >= until:
                        raise TimeoutError("Another LiteSolve build is still active") from exc
                    time.sleep(.3)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def _machine_value(key, name):
    """Read new installation paths even if this console predates the installer."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return winreg.QueryValueEx(handle, name)[0]
    except (ImportError, OSError):
        return None


def _dirs(*values):
    for value in values:
        if value:
            path = Path(os.path.expandvars(str(value).strip().strip('"')))
            if path.is_absolute():
                yield path


def _mpi_dirs(name):
    key = r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'
    yield from _dirs(os.environ.get(name), _machine_value(key, name))


def nvidia_smi():
    import shutil
    if not WINDOWS:
        return shutil.which('nvidia-smi')
    found=shutil.which('nvidia-smi.exe')
    if found:
        return found
    for path in (Path(os.environ['SystemRoot'])/'System32/nvidia-smi.exe',
                 Path(os.environ['ProgramFiles'])/'NVIDIA Corporation/NVSMI/nvidia-smi.exe'):
        if path.is_file():
            return str(path)
    return None


def mpi_executable():
    import shutil
    if not WINDOWS:
        return shutil.which(os.environ.get('MPIEXEC', 'mpiexec'))
    override = os.environ.get('MPIEXEC','').strip().strip('"')
    if override:
        found = shutil.which(os.path.expandvars(override))
        if found:
            return found
    bins = list(_mpi_dirs('MSMPI_BIN'))
    install = _machine_value(r'SOFTWARE\Microsoft\MPI', 'InstallRoot')
    bins.extend(root/'Bin' for root in _dirs(install))
    for name in ('ProgramW6432', 'ProgramFiles', 'ProgramFiles(x86)'):
        bins.extend(p/'Microsoft MPI'/'Bin' for p in _dirs(os.environ.get(name)))
    # Do not mistake an unrelated mpiexec on PATH for Microsoft MPI.
    bins.extend(p for p in _dirs(*os.environ.get('PATH','').split(os.pathsep))
                if p.parent.name.casefold()=='microsoft mpi')
    for directory in bins:
        exe = directory/'mpiexec.exe'
        if exe.is_file():
            return str(exe)
    return None


def mpi_sdk_paths():
    roots = [p/'Microsoft SDKs'/'MPI' for p in _dirs(
        os.environ.get('ProgramFiles(x86)'), os.environ.get('ProgramFiles'))]
    includes = [*_mpi_dirs('MSMPI_INC'), *(p/'Include' for p in roots)]
    libs = [*_mpi_dirs('MSMPI_LIB64'), *(p/'Lib'/'x64' for p in roots)]
    inc = next((p for p in includes if (p/'mpi.h').is_file()), None)
    lib = next((p/'msmpi.lib' for p in libs if (p/'msmpi.lib').is_file()), None)
    return inc, lib


def paraview_executable(preferred=None):
    """Find desktop ParaView independently of the solver's MPI installation."""
    import shutil
    if not WINDOWS:
        return shutil.which('paraview')
    if preferred and Path(preferred).is_file():
        return str(preferred)
    roots=list(_dirs(os.environ.get('ProgramW6432'), os.environ.get('ProgramFiles')))
    roots.extend(path/'Programs' for path in _dirs(os.environ.get('LOCALAPPDATA')))
    for root in roots:
        for exe in sorted(root.glob('ParaView*/bin/paraview.exe'), reverse=True):
            if exe.is_file():
                return str(exe)
    return shutil.which('paraview.exe')


def run_build(component, arch=None):
    import subprocess
    cmd=[sys.executable, '-X', 'utf8', str(ROOT/'windows'/'build.py'),component]
    if arch:
        cmd.extend(['--arch',arch])
    subprocess.run(cmd, cwd=ROOT, check=True)
