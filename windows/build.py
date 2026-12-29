# SPDX-License-Identifier: GPL-3.0-or-later
"""Build native Windows x64 targets. No shell profile or WSL required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
CPU = BASE/'app/cpu_mpi'
GPU = BASE/'app/perf13'
WALL = GPU/'wall_sst'
MPI_BIN = CPU/'build/cpu_mpi'
GPU_BIN = WALL/'build'
DEFINES = ['NODALS_BF3_LR','NODALS_BF3_STAB','NODALS_BF3_FULL32',
           'NODALS_SCALAR_DIRECT','NODALS_WALL_SPLIT']


def checked_toolchain(env):
    for program in ('cl.exe','link.exe','rc.exe'):
        if not shutil.which(program,path=env['PATH']):
            raise RuntimeError('Missing '+program+'. Check MSVC x64 tools and Windows SDK.')
    for key,filename in [('INCLUDE','windows.h'),('INCLUDE','vector'),('LIB','kernel32.lib')]:
        if not any((Path(folder)/filename).is_file()
                   for folder in env.get(key,'').split(os.pathsep) if folder):
            raise RuntimeError('Cannot find '+filename+'. Install the C++ workload and Windows SDK.')
    return env


def toolchain():
    """Discover the x64 MSVC toolset without changing the user's environment."""
    env = {key.upper():value for key,value in os.environ.items()}
    if env.get('VSCMD_ARG_TGT_ARCH')=='x64' and shutil.which('cl.exe'):
        try:
            return checked_toolchain(env)
        except RuntimeError:
            pass  # The current console may have an incomplete SDK environment.
    locator = Path(env['PROGRAMFILES(X86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
    if not locator.is_file():
        raise RuntimeError('Install Visual Studio 2022 Build Tools with Desktop development with C++ and Windows SDK.')
    roots = subprocess.check_output([str(locator),'-products','*','-version','[17.0,18.0)',
        '-latest','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
        '-property','installationPath','-utf8'], encoding='utf-8-sig').strip()
    if not roots:
        raise RuntimeError('Missing VS 2022 x64 C++ tools. Select Desktop development with C++ in Visual Studio Installer.')
    script = Path(roots)/'VC/Auxiliary/Build/vcvars64.bat'
    # Only the fixed, local VS batch filename goes through cmd.exe.
    out = subprocess.check_output([env['COMSPEC'],'/d','/u','/c','call vcvars64.bat >nul && set'],
                                  cwd=script.parent).decode('utf-16-le')
    for line in out.splitlines():
        k,sep,v=line.partition('=')
        if k and sep:
            env[k.upper()]=v
    if not shutil.which('cl.exe',path=env['PATH']):
        raise RuntimeError('Cannot find the x64 MSVC compiler after vcvars64.bat.')
    return checked_toolchain(env)


def sdk():
    sys.path.insert(0,str(BASE/'app'))
    from lite_runtime import mpi_sdk_paths
    inc,lib=mpi_sdk_paths()
    if not inc or not lib:
        raise RuntimeError('Microsoft MPI SDK is incomplete. Run Repair-CPU.cmd for msmpisdk.msi.')
    return inc,lib


def cpu_options(env):
    """Clang's vector extensions implement the original four/eight-lane assembly."""
    root=env.get('VSINSTALLDIR','')
    llvm=Path(root)/'VC/Tools/Llvm/x64/bin/clang-cl.exe'
    clang=str(llvm) if root and llvm.is_file() else shutil.which('clang-cl.exe',path=env['PATH'])
    if clang and os.environ.get('LITESOLVE_SIMD','auto')!='off':
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as features
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__ as features
        if features.get('AVX2'):
            return clang,['/arch:AVX2','/clang:-ffp-contract=off']
    return 'cl.exe',['/DNODALS_MPI_NO_AVX2']


def installed_cuda_path():
    if sys.platform=='win32':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment') as key:
                return Path(winreg.QueryValueEx(key,'CUDA_PATH')[0])
        except OSError:
            pass
    return None


def find_nvcc(env):
    """Find the compiler for both the GUI and Build-GPU.cmd, even with a stale PATH."""
    override=env.get('NVCC','').strip().strip('"')
    compiler=shutil.which(override or 'nvcc.exe',path=env['PATH'])
    if override and not compiler:
        raise RuntimeError(f'Cannot locate NVCC at {override}. Correct or clear the NVCC variable.')
    if not compiler:
        roots=[Path(env['CUDA_PATH'])] if env.get('CUDA_PATH') else []
        current=installed_cuda_path()
        if current:
            roots.append(current)
        roots.extend(Path(env[k]) for k in sorted(env,reverse=True)
                     if k.startswith('CUDA_PATH_V') and env[k])
        parent=Path(env['PROGRAMFILES'])/'NVIDIA GPU Computing Toolkit'/'CUDA'
        versions=[p for p in parent.glob('v*') if re.fullmatch(r'v[0-9]+(?:[.][0-9]+)*',p.name)]
        roots.extend(sorted(versions,key=lambda p:tuple(map(int,p.name[1:].split('.'))),reverse=True))
        compiler=next((p for root in roots for p in
                       (root/'bin/nvcc.exe',root/'bin/x64/nvcc.exe') if p.is_file()),None)
    if not compiler:
        raise RuntimeError('Cannot find nvcc.exe. Run Repair-GPU.cmd or set NVCC to the full compiler path.')
    compiler=Path(compiler).resolve()
    bindir=compiler.parent
    if bindir.name.lower()=='x64' and bindir.parent.name.lower()=='bin':
        bindir=bindir.parent
    if bindir.name.lower()=='bin':
        env['CUDA_PATH']=str(bindir.parent)
    # Keep the change local to compiler processes. The user PATH stays intact.
    env['PATH']=os.pathsep.join(dict.fromkeys((str(compiler.parent),str(bindir),env['PATH'])))
    return str(compiler)


def cuda_arch(gpu=0):
    arch = os.environ.get('CUDA_ARCH')
    if not arch:
        sys.path.insert(0,str(BASE/'app'))
        from lite_runtime import nvidia_smi
        cap=subprocess.check_output([nvidia_smi() or 'nvidia-smi','-i',str(gpu),'--query-gpu=compute_cap',
                                     '--format=csv,noheader,nounits'],text=True).strip()
        arch='sm_'+cap.replace('.','')
    if not re.fullmatch(r'sm_[0-9]{2,3}[a-z]?',arch):
        raise ValueError('Set CUDA_ARCH to the target architecture, for example sm_86.')
    return arch


def build(component,arch=None,force=False):
    if sys.platform!='win32' or sys.maxsize<=2**32:
        raise RuntimeError("Run this builder with native Windows x64 Python.")
    env=toolchain()
    common=['/nologo','/std:c++17','/O2','/EHsc','/MD','/utf-8','/bigobj','/fp:precise',
            '/DNOMINMAX','/DWIN32_LEAN_AND_MEAN','/D_CRT_SECURE_NO_WARNINGS','/DNDEBUG']
    defs=['/D'+x for x in DEFINES]
    def compile_one(output,cmd,inputs,*,cuda=False,link=(),resource=None):
        # Each target gets a private staging folder. Failed builds cannot
        # replace a working DLL or leave partially written cache entries.
        output.parent.mkdir(parents=True,exist_ok=True)
        stamp=output.with_suffix(output.suffix+'.stamp')
        info=[list(map(str,cmd)),list(map(str,link)),env.get('VCTOOLSVERSION'),
              env.get('WINDOWSSDKVERSION'),env.get('CUDA_PATH')]
        digest=hashlib.sha256(json.dumps(info).encode())
        for path in sorted(set([Path(__file__),*inputs])):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        key=digest.hexdigest()
        if not force and output.is_file() and stamp.is_file() and stamp.read_text()==key:
            print('Current',output.name,flush=True)
            return
        with tempfile.TemporaryDirectory(dir=output.parent,prefix='obj-') as temp:
            staged=Path(temp)/output.name
            if resource:
                rc=shutil.which('rc.exe',path=env['PATH'])
                if not rc:
                    raise RuntimeError('Resource compiler missing. Run Setup-Windows.cmd to check the Windows SDK.')
                res=Path(temp)/'app.res'
                subprocess.run([rc,'/nologo','/fo',str(res),resource.name],
                               env=env,cwd=resource.parent,check=True)
                link=[*link,str(res)]
            if cuda:
                args=[*cmd,'-o',output.name]
            else:
                args=[*cmd,'/Fe'+output.name,'/link','/INCREMENTAL:NO','/STACK:16777216',*link]
            # CreateProcess resolves the executable using the parent's search path.
            # Use an absolute path even when only vcvars64 knows about cl.exe.
            args[0]=shutil.which(str(args[0]),path=env['PATH'])
            if not args[0]:
                raise RuntimeError('Compiler not found in the selected toolchain: '+str(cmd[0]))
            print('Building',output.name,'with',args[0],flush=True)
            subprocess.run(list(map(str,args)),env=env,cwd=temp,check=True)
            staged.replace(output)
            stamp.write_text(key)

    def sources(*dirs):
        return [p for root in dirs for p in root.rglob('*') if p.is_file() and
                p.suffix in ('.hpp','.h','.inc','.cpp','.cu','.cuh') and 'build' not in p.parts]
    def host_dll(target,src,flags=(),deps=()):
        compile_one(target,['cl.exe',*common,'/LD',*flags,src],[src,*deps])
    if component=='launcher':
        src=BASE/'windows/launcher.cpp'
        rc=BASE/'windows/launcher.rc'
        compile_one(BASE/'LiteSolve-A.exe',['cl.exe',*common,src],
                    [src,rc,BASE/'windows/LiteSolve-A.ico'],resource=rc,
                    link=['/SUBSYSTEM:WINDOWS','user32.lib'])
    elif component=='cpu':
        inc,lib=sdk()
        deps=sources(CPU/'mpi',CPU/'src')
        host_dll(MPI_BIN/'libdistance.dll',CPU/'src/wall_distance.cpp',['/openmp'],deps)
        compiler,simd=cpu_options(env)
        print('CPU assembly', 'AVX2' if '/arch:AVX2' in simd else 'portable MSVC')
        unit=BASE/'windows/win_memory.cpp'
        compile_one(MPI_BIN/'nodals_mpi.exe',
                    [compiler,*common,*simd,*defs,'/I'+str(inc),'/I'+str(inc/'x64'),
                     CPU/'mpi/main.cpp',unit],[*deps,unit,inc/'mpi.h',lib],
                    link=[lib,'psapi.lib','shell32.lib'])
    elif component=='gpu':
        if not arch:arch=cuda_arch()
        if not re.fullmatch(r'sm_[0-9]{2,3}[a-z]?',arch):raise ValueError('Invalid CUDA_ARCH')
        nvcc=find_nvcc(env)
        print('CUDA compiler',nvcc,'target',arch,flush=True)
        src=GPU/'src'
        wall_src=WALL/'src_a4_adaptive'
        deps=sources(src,GPU/'vendor',wall_src)
        host_dll(GPU_BIN/'libhostcsr.dll',src/'host_csr.cpp',['/openmp'])
        host_dll(GPU_BIN/'libdistance.dll',wall_src/'wall_distance.cpp',['/openmp'],deps)
        host_dll(GPU_BIN/'libtau11_audit.dll',wall_src/'rans_native.cpp',
                 ['/I'+str(src),*defs],deps)
        audit=WALL/'AUDIT_WALL_MODE.cpp'
        compile_one(GPU_BIN/'audit_wall_mode_tau.exe',['cl.exe',*common,audit],[audit,*deps])
        gpu=[nvcc,'-std=c++17','-O3','-arch='+arch,'-x','cu','--shared',
             '-Xcompiler=/MD,/bigobj,/utf-8,/EHsc','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',
             '-D_CRT_SECURE_NO_WARNINGS']
        compile_one(GPU_BIN/'libsimple.dll',[*gpu,'-DSMP_PMIS',src/'simple_native.cpp'],
                    deps,cuda=True)
        compile_one(GPU_BIN/'librans_a4_adaptive_full32_wall_split.dll',
                    [*gpu,'-I'+str(src),'-I'+str(GPU/'vendor/nodals_amg'),
                     *['-D'+d for d in DEFINES],wall_src/'rans_native.cpp'],deps,cuda=True)
    else:
        raise ValueError(component)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component',choices=('cpu','gpu','launcher'))
    parser.add_argument('--arch')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    build(args.component,args.arch,args.force)
