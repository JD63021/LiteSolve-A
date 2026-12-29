# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive NVIDIA setup for the native Windows GPU workers."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request
import webbrowser

import build
import repair_cpu
from lite_runtime import nvidia_smi

# NVIDIA's official offline toolkit. SHA256 from the Microsoft WinGet manifest
# manifests/n/Nvidia/CUDA/12.9/Nvidia.CUDA.installer.yaml.
CUDA_FILE = 'cuda_12.9.1_576.57_windows.exe'
CUDA_URL = 'https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/' + CUDA_FILE
CUDA_SHA256 = 'f0ca7cc7b4cea2fac2c4951819d2a9caea31e04000e9110e2048719525f8ea0e'
CUDA_PAGE = 'https://developer.nvidia.com/cuda-12-9-1-download-archive'
DRIVER_PAGE = 'https://www.nvidia.com/en-us/drivers/'
LIMIT = 6 * 1024**3


def yes(question):
    return input(question+' [y/N] ').strip().lower() in ('y','yes')


def has_adapter():
    """Also identify a display controller whose NVIDIA driver is missing."""
    ps=shutil.which('powershell.exe')
    if not ps:
        return None
    try:
        data=subprocess.check_output([ps,'-NoProfile','-NonInteractive','-Command',
            "$ErrorActionPreference='Stop'; Get-CimInstance Win32_VideoController | "
            "ForEach-Object { $_.PNPDeviceID }"],stderr=subprocess.STDOUT,timeout=20)
        return b'VEN_10DE' in data.upper() if data.strip() else None
    except (OSError,subprocess.SubprocessError):
        return None


def query_gpu(index):
    smi=nvidia_smi()
    if not smi:
        return None
    try:
        result=subprocess.check_output([smi,'-i',str(index),
            '--query-gpu=name,driver_version,compute_cap','--format=csv,noheader,nounits'],
            text=True,stderr=subprocess.STDOUT,timeout=20)
    except (OSError,subprocess.SubprocessError) as err:
        print('NVIDIA driver query failed.',err)
        return None
    cols=[s.strip() for s in result.strip().rsplit(',',2)]
    if len(cols)!=3 or not re.fullmatch(r'\d{1,2}\.\d',cols[2]):
        print('Unable to identify GPU architecture.',result.strip())
        return None
    name,driver,cap=cols
    print('NVIDIA GPU',index,name,'| driver',driver,'| compute capability',cap)
    return 'sm_'+cap.replace('.','')


def get_toolkit(folder):
    target=folder/CUDA_FILE
    for src in (Path.home()/'Downloads'/CUDA_FILE,repair_cpu.ROOT/CUDA_FILE,None):
        if src and not src.is_file():
            continue
        if src:
            print('Checking local installer',src)
            source=src.open('rb')
        else:
            print('Downloading',CUDA_URL,flush=True)
            source=urllib.request.urlopen(CUDA_URL,timeout=180)
        total=0
        milestone=128
        h=hashlib.sha256()
        with source, target.open('wb') as out:
            while True:
                data=source.read(4*1024**2)
                if not data:
                    break
                total+=len(data)
                if total>LIMIT:
                    raise ValueError('CUDA download exceeded size limit.')
                out.write(data)
                h.update(data)
                if total>=milestone*1024**2:
                    print('Checked',total//1024**2,'MiB',flush=True)
                    milestone+=128
        if h.hexdigest()==CUDA_SHA256:
            return target
        target.unlink()
        print('Installer checksum mismatch. Discarded the temporary copy.')
    raise ValueError('Unable to verify CUDA Toolkit. No installer was opened.')


def compiler_probe(env,arch):
    """Compile and link, without running GPU code. Check cl, headers and cudart too."""
    nvcc=build.find_nvcc(env)
    version=subprocess.check_output([nvcc,'--version'],env=env,text=True,timeout=25)
    print('CUDA compiler',nvcc,flush=True)
    print(next((s for s in version.splitlines() if 'release' in s),version.strip()))
    with tempfile.TemporaryDirectory(prefix='LiteSolve-CUDA-check-') as td:
        src=Path(td)/'check.cu'
        src.write_text('#include <cuda_runtime.h>\n__global__ void probe(){}\n'
                       'int main(){int n=0;return cudaGetDeviceCount(&n);}\n',encoding='ascii')
        proc=subprocess.run([nvcc,'-std=c++17','-arch='+arch,src.name,'-o','check.exe'],
                            env=env,cwd=td,timeout=180)
        if proc.returncode or not (Path(td)/'check.exe').is_file():
            raise RuntimeError('CUDA compile/link failed for '+arch+
                '. Check the CUDA development files, MSVC version and Windows SDK.')
    print('CUDA compiler and linker ready for',arch,flush=True)


def ensure_gpu(required=False,index=0):
    arch=query_gpu(index)
    if not arch:
        found=has_adapter()
        if found is False and not required:
            print('No NVIDIA display adapter detected. Skipping CUDA.')
        else:
            print('NVIDIA GPU or driver unavailable. Check GPU',index,'and nvidia-smi.')
            if (required or found) and yes('Open the official NVIDIA driver download page?'):
                webbrowser.open(DRIVER_PAGE)
            print('After driver setup or a restart, run Repair-GPU.cmd.')
        return False
    if int(arch[3:])<60:
        print('The GPU solvers require compute capability 6.0 or higher.')
        return False
    target=os.environ.get('CUDA_ARCH') or arch
    if not re.fullmatch(r'sm_[0-9]{2,3}[a-z]?',target):
        print('Correct CUDA_ARCH or clear it for automatic GPU detection.')
        return False
    env=build.toolchain()
    try:
        compiler_probe(env,target)
        return True
    except (RuntimeError,OSError,subprocess.SubprocessError) as err:
        print('CUDA Toolkit check failed.',err)
    if env.get('NVCC'):
        print('An explicit NVCC path is set. Fix or clear it, then run Repair-GPU.cmd.')
        return False
    print('The NVIDIA driver and compiler are separate installations.')
    print('CUDA Toolkit 12.9.1 is a multi-GB download. Use Custom installation to keep')
    print('a newer display driver. Include the compiler, development files and runtime.')
    if not yes('Get and open the verified NVIDIA CUDA Toolkit 12.9.1 installer?'):
        print('Skipped CUDA. Run Repair-GPU.cmd later.')
        return False
    try:
        with tempfile.TemporaryDirectory(prefix='LiteSolve-CUDA-',ignore_cleanup_errors=True) as td:
            repair_cpu.open_installer(get_toolkit(Path(td)))
        # The installer cannot refresh this console's environment.
        fresh=build.toolchain()
        preferred=Path(fresh['PROGRAMFILES'])/'NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin/nvcc.exe'
        if preferred.is_file():
            fresh['NVCC']=str(preferred)
        compiler_probe(fresh,target)
        # Ensure the same compiler is discoverable by launches after setup.
        if preferred.is_file() and Path(build.find_nvcc(build.toolchain())).resolve()!=preferred.resolve():
            print('Multiple CUDA toolkits found. Set NVCC to',preferred,'before opening the app.')
            return False
        return True
    except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as err:
        print('Could not complete CUDA setup.',err)
        print('Manual installer',CUDA_PAGE)
        print('After completing installation, rerun Repair-GPU.cmd.')
        return False
