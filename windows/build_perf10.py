# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Windows PERF10 build, isolated from the working PERF13 binaries."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from build import BASE, DEFINES, cuda_arch, find_nvcc, toolchain

APP=BASE/'app'
ROOT=APP/'perf10'
SRC=ROOT/'src'
WALL=ROOT/'wall_sst'
RANS=WALL/'src_a4_adaptive'
OUT=WALL/'build'
VARIANT='librans_a4_adaptive_full32_wall_split.dll'


def compile_all(arch, force=False):
    if sys.platform!='win32' or sys.maxsize<=2**32:
        raise RuntimeError('Run with 64-bit native Windows Python.')
    if not re.fullmatch('sm_[0-9]{2,3}[a-z]?',arch) or int(re.search('[0-9]+',arch).group())<60:
        raise ValueError('PERF10 requires a GPU with double precision atomicAdd support (sm_60 or higher).')
    env=toolchain()
    nvcc=find_nvcc(env)
    cl=shutil.which('cl.exe',path=env['PATH'])
    if not cl:
        raise RuntimeError('Install Visual Studio 2022 C++ tools with Windows SDK.')
    print('PERF10 compiler',nvcc,'target',arch,flush=True)
    common=['/nologo','/std:c++17','/O2','/MD','/EHsc','/fp:precise','/bigobj',
            '/utf-8','/DNOMINMAX','/DWIN32_LEAN_AND_MEAN','/D_CRT_SECURE_NO_WARNINGS']
    cuda=[nvcc,'-std=c++17','-O3','-arch='+arch,'-x','cu','--shared',
          '-Xcompiler=/MD,/bigobj,/utf-8,/EHsc','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',
          '-D_CRT_SECURE_NO_WARNINGS','-I'+str(SRC),'-I'+str(ROOT/'vendor/nodals_amg')]
    digest=hashlib.sha256()
    for p in sorted([Path(__file__),WALL/'AUDIT_WALL_MODE.cpp']+
                    [p for directory in (SRC,RANS,ROOT/'vendor') for p in directory.rglob('*')
                     if p.suffix in ('.hpp','.h','.inc','.cpp','.cu','.cuh')]):
        digest.update(str(p.relative_to(BASE)).encode())
        digest.update(p.read_bytes())

    def compile_one(name,args):
        target=OUT/name
        stamp=OUT/(name+'.stamp')
        args=list(map(str,args))
        h=digest.copy()
        h.update(json.dumps([args,env.get('VCTOOLSVERSION'),env.get('WINDOWSSDKVERSION'),
                             Path(args[0]).stat().st_mtime_ns]).encode())
        if not force and target.is_file() and stamp.exists() and stamp.read_text()==h.hexdigest():
            print('Current PERF10',name,flush=True)
            return
        print('Building PERF10',name,flush=True)
        with tempfile.TemporaryDirectory(dir=OUT,prefix='obj-') as tmp:
            subprocess.run(args,cwd=tmp,env=env,check=True)
            (Path(tmp)/name).replace(target)
            stamp.write_text(h.hexdigest())
    for name,source in [('libhostcsr.dll',SRC/'host_csr.cpp'),('libdistance.dll',RANS/'wall_distance.cpp'),
                        ('audit_wall_mode_tau.exe',WALL/'AUDIT_WALL_MODE.cpp')]:
        flags=['/LD','/openmp'] if name.endswith('.dll') else []
        compile_one(name,[cl,*common,*flags,source,'/Fe'+name,'/link','/INCREMENTAL:NO','/STACK:16777216'])
    compile_one('libsimple.dll',[*cuda,'-DSMP_PMIS',SRC/'simple_native.cpp','-o','libsimple.dll'])
    compile_one(VARIANT,[*cuda,*['-D'+d for d in DEFINES],RANS/'rans_native.cpp','-o',VARIANT])


def verify(check_fgmres=False):
    for name,symbols in [
            ('libhostcsr.dll',['host_csr_count','host_nodal_gather']),
            ('libdistance.dll',['wall_distances_parallel']),
            ('libsimple.dll',['simple_perf5_solve','simple_resident_fg_stats','simple_resident_fg_selftest']),
            (VARIANT,['rans_a4_adaptive_set','rans_perf5_view','rans_perf7_fixed'])]:
        dll=ctypes.CDLL(str(OUT/name))
        for symbol in symbols:
            getattr(dll,symbol)
        if name=='libsimple.dll' and (dll.simple_is_cuda()!=1 or dll.simple_pmis_available()!=1):
            raise RuntimeError('PERF10 requires CUDA SIMPLE and PMIS AMG.')
        if name=='libsimple.dll' and check_fgmres:
            test=dll.simple_resident_fg_selftest
            test.argtypes=[ctypes.c_char_p,ctypes.c_int]
            test.restype=ctypes.c_int
            message=ctypes.create_string_buffer(2048)
            if test(message,len(message)):
                raise RuntimeError('PERF10 native FGMRES check failed. '+message.value.decode(errors='replace'))
            print('PERF10 FGMRES + SIMPLE native matrix check passed.',flush=True)
        if name==VARIANT and dll.rans_is_cuda()!=1:
            raise RuntimeError('PERF10 RANS was built without CUDA.')
    subprocess.run([str(OUT/'audit_wall_mode_tau.exe')],cwd=WALL,check=True)
    print('PERF10 CUDA libraries and wall audit passed.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch')
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--check-fgmres',action='store_true',
                        help='Check an eight-unknown system with a known solution on the selected GPU')
    args=parser.parse_args()
    sys.path.insert(0,str(APP))
    from lite_runtime import build_lock
    if args.check_fgmres:
        from perf13.runner import device
        device(args.gpu,engine='PERF10')
        os.environ.update(NODALS_RESIDENT_FG_TOL='1e-11',NODALS_RESIDENT_FG_RESTART='8',
                          NODALS_RESIDENT_FG_CAP='64')
    OUT.mkdir(exist_ok=True,parents=True)
    with build_lock(OUT/'.build.lock'):
        compile_all(args.arch or cuda_arch(args.gpu),args.force)
        verify(args.check_fgmres)


if __name__=='__main__':
    main()
