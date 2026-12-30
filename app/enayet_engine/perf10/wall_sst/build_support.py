"""Build the imported wall-SST native variants without modifying existing libraries."""
import os, subprocess, sys, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
BUILD=ROOT/'build'

def compile_if_changed(output,cmd,deps):
    output=Path(output)
    signature=hashlib.sha256(json.dumps(cmd).encode())
    for p in sorted(set(map(Path,deps))):
        if p.is_file():signature.update(str(p).encode());signature.update(p.read_bytes())
    stamp=output.with_suffix(output.suffix+'.sha256')
    digest=signature.hexdigest()
    if output.is_file() and stamp.is_file() and stamp.read_text()==digest:return False
    print('WALL_SST_BUILD',output.name,flush=True)
    temp=output.with_suffix(output.suffix+'.tmp')
    subprocess.run([*cmd,'-o',str(temp)],cwd=ROOT,check=True)
    temp.replace(output);stamp.write_text(digest);return True

def prepare(cfg,casefile):
    BUILD.mkdir(exist_ok=True)
    cxx=os.environ.get('CXX','g++');nvcc=os.environ.get('NVCC','nvcc');arch=os.environ.get('CUDA_ARCH','sm_86')
    common=[cxx,'-std=c++17','-O3','-shared','-fPIC']
    gpu=[nvcc,'-std=c++17','-O3','-arch='+arch,'-x','cu','-shared','-Xcompiler=-fPIC']
    src=PARENT/'src'
    vs=ROOT/'src_a4_adaptive'
    vendor=PARENT/'vendor/nodals_amg'
    deps=[f for d in (src,vs,vendor) for f in d.rglob('*') if f.is_file()]
    flags=['-DNODALS_BF3_LR','-DNODALS_BF3_STAB','-DNODALS_BF3_FULL32','-DNODALS_SCALAR_DIRECT','-DNODALS_WALL_SPLIT']
    gpu+=['-I'+str(src),'-I'+str(vendor)]
    compile_if_changed(BUILD/'libhostcsr.so',common+['-ffp-contract=off','-fopenmp',str(src/'host_csr.cpp')],deps)
    compile_if_changed(BUILD/'libdistance.so',common+['-fopenmp',str(vs/'wall_distance.cpp')],deps)
    audit=BUILD/'audit_wall_mode_tau'
    compile_if_changed(audit,[cxx,'-std=c++17','-O2',str(ROOT/'AUDIT_WALL_MODE.cpp')],deps+[ROOT/'AUDIT_WALL_MODE.cpp'])
    subprocess.run([str(audit)],cwd=ROOT,check=True)
    compile_if_changed(BUILD/'libsimple.so',gpu+['-DSMP_PMIS',str(src/'simple_native.cpp')],deps)
    compile_if_changed(BUILD/'librans_a4_adaptive_full32_wall_split.so',gpu+flags+[str(vs/'rans_native.cpp')],deps)
