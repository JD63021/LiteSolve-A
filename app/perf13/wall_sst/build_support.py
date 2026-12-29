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
    if sys.platform == 'win32':
        from lite_runtime import run_build
        if cfg.get('wall_profile')!='split' or cfg.get('scalar_reconstruction')!='direct':
            raise ValueError('Windows PERF13 requires the bundled split wall, direct scalar variant.')
        os.environ['NODALS_BF3_MOMENTS']='full32_wall_split'
        run_build('gpu',os.environ['CUDA_ARCH'])
        from a4_adaptive import ensure_native_variant
        ensure_native_variant('gpu')
        # Preserve the same native wall and CPU/GPU assembly checks as Linux.
        subprocess.run([str(BUILD/'audit_wall_mode_tau.exe')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'AUDIT_TAU.py'),str(casefile)],
                       cwd=ROOT,check=True)
        return
    cxx=os.environ.get('CXX','g++');nvcc=os.environ.get('NVCC','nvcc');arch=os.environ.get('CUDA_ARCH','sm_86')
    common=[cxx,'-std=c++17','-O3','-shared','-fPIC']
    gpu=[nvcc,'-std=c++17','-O3','-arch='+arch,'-x','cu','-shared','-Xcompiler=-fPIC']
    src=PARENT/'src';vendor=PARENT/'vendor';incs=[src/'pmis_session.inc',vendor/'nodals_amg/hybrid_cf_overload.inc']
    for p in incs:
        if not p.is_file():raise FileNotFoundError('Required published source include missing: '+str(p))
    deps=[*src.rglob('*'),*vendor.rglob('*')]
    compile_if_changed(BUILD/'libsimple.so',gpu+['-Xcompiler=-pthread','-DSMP_PMIS',str(src/'simple_native.cpp')],deps)
    compile_if_changed(BUILD/'libhostcsr.so',common+['-ffp-contract=off','-fopenmp',str(src/'host_csr.cpp')],[src/'host_csr.cpp'])
    vs=ROOT/'src_a4_adaptive'
    compile_if_changed(BUILD/'libdistance.so',common+['-fopenmp',str(vs/'wall_distance.cpp')],list(vs.glob('*.hpp'))+[vs/'wall_distance.cpp'])
    for name,header in [('tau','src_a4_adaptive')]:
        source=ROOT/'AUDIT_WALL_MODE.cpp'
        audit_source=BUILD/('audit_wall_mode_'+name+'.cpp')
        body=source.read_text().replace('src_a4_adaptive/tet_assembly.hpp',header+'/tet_assembly.hpp')
        if not audit_source.exists() or audit_source.read_text()!=body:audit_source.write_text(body)
        output=BUILD/('audit_wall_mode_'+name)
        if compile_if_changed(output,[cxx,'-std=c++17','-O2','-I'+str(ROOT),str(audit_source)], [audit_source,* (ROOT/header).glob('*.hpp')]):subprocess.run([str(output)],check=True)
    arm='full32_direct' if cfg['scalar_reconstruction']=='direct' else 'full32'
    if cfg.get('wall_profile','fused')=='split':arm='full32_wall_split'
    os.environ['NODALS_BF3_MOMENTS']=arm
    from a4_adaptive import ensure_native_variant
    ensure_native_variant('gpu')
    lib=BUILD/'librans_a4_adaptive_full32_wall_split.so'
    audit=BUILD/'ktau_fp32.ok'
    audit_py=ROOT/'AUDIT_TAU.py'
    sources=ROOT/'src_a4_adaptive'
    if not audit.exists() or audit.stat().st_mtime_ns<max(lib.stat().st_mtime_ns,audit_py.stat().st_mtime_ns):
        flags=['-DNODALS_BF3_LR','-DNODALS_BF3_STAB','-DNODALS_BF3_FULL32','-DNODALS_SCALAR_DIRECT','-DNODALS_WALL_SPLIT']
        compile_if_changed(BUILD/'libtau11_audit.so',common+['-I'+str(src),*flags,str(sources/'rans_native.cpp')],list(sources.glob('*'))+list(src.glob('*')))
        subprocess.run([sys.executable,str(audit_py),str(casefile)],cwd=ROOT,check=True)
        audit.touch()
