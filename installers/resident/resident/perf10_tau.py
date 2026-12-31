# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare a private copy of the installed PERF10 worker. Original builds stay intact."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

def edit(path,changes):
    source=path.read_text()
    for old,new,count in changes:
        if source.count(old)!=count:
            raise RuntimeError(f'Unexpected PERF10 code in {path.name} near {old!r}. Expected the installed LiteSolve resident solver.')
        source=source.replace(old,new)
    if path.suffix=='.py':compile(source,str(path),'exec')
    path.write_text(source)

def patch(wall,shared):
    src=wall/'src_a4_adaptive'
    shutil.copy2(shared/'src_a4_adaptive/tau_floor.hpp',src/'tau_floor.hpp')
    shutil.copy2(shared/'tau_control.py',wall/'tau_control.py')
    edit(src/'rans_native.cpp',[
        ('#include "perf3_cache.hpp"','#include "tau_floor.hpp"\n#include "perf3_cache.hpp"',1),
        ('tau=fmax(tau,1e-8)','tau=fmax(tau,min_tau64())',2),
        ('tau=fmaxf(tau,1e-8f)','tau=fmaxf(tau,min_tau32())',1),
        ('if(v<1e-8)p5_count(cnt)','if(v<min_tau64())p5_count(cnt)',1),
        ('lo=fmax(1e-8,o/2.)','lo=fmax(min_tau64(),o/2.)',1)])
    edit(src/'nut_projection.hpp',[
        ('T=fmax(T,1e-8)','T=fmax(T,min_tau64())',1),
        ('T=fmaxf(T,1e-8f)','T=fmaxf(T,min_tau32())',1)])
    edit(wall/'run_a4_adaptive.py',[
        (';native.configure_perf3(cfg)','\n    from tau_control import configure_floor\n    tau_floor=configure_floor(native,cfg)\n    native.configure_perf3(cfg)',1),
        ('ty<1e-8','ty<tau_floor',1),('lo=np.maximum(1e-8,tau/2)','lo=np.maximum(tau_floor,tau/2)',1)])
    # Extend the existing pipe reference in this private worker only.
    runner=wall/'run_a4_adaptive.py'
    old="cfg.get('benchmark_spec',{}).get('id')!='smooth_pipe_50D'"
    if old in runner.read_text():
        edit(runner,[(old,"cfg.get('benchmark_spec',{}).get('id') not in ('smooth_pipe_50D','turbulent_pipe_500D')",1)])
    checks=wall/'resident_audit.py'
    if checks.is_file() and 'np.maximum(tau,1e-8)' in checks.read_text():
        edit(checks,[('def k_load_scale(X, E, k, tau):','def k_load_scale(X, E, k, tau, tau_floor=1e-8):',1),
                     ('np.maximum(tau,1e-8)','np.maximum(tau,tau_floor)',1)])
        edit(wall/'native_a4_adaptive.py',[('k_load_scale(self.x,self.cells[:,:4],k,tau)',
            "k_load_scale(self.x,self.cells[:,:4],k,tau,getattr(self,'tau_floor',1e-8))",1)])
    # Serialize the first build for multiple simultaneous GUI sessions.
    edit(wall/'a4_adaptive.py',[('def ensure_native_variant(backend):',
        """def ensure_native_variant(backend):
    import fcntl
    with (Path(__file__).resolve().parent/'build'/'.compile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _locked_native_variant(backend)

def _locked_native_variant(backend):""",1)])

def prepare(wall):
    wall=wall.resolve()
    base=Path(__file__).resolve().parents[3]
    shared=base/'app/perf13/wall_sst'
    cache=base/'.tau-cache'
    cache.mkdir(exist_ok=True)
    key=hashlib.sha256(str(wall).encode())
    key.update(os.environ.get('CUDA_ARCH','sm_86').encode())
    for f in [Path(__file__),shared/'tau_control.py',shared/'src_a4_adaptive/tau_floor.hpp',
              *sorted(wall.glob('*.py')),*sorted((wall/'src_a4_adaptive').rglob('*'))]:
        if f.is_file():
            key.update(f.name.encode())
            key.update(f.read_bytes())
    dest=cache/key.hexdigest()[:18]
    with (cache/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                root=Path(tmp)/'module'
                copy=root/'wall_sst'
                build=copy/'build'
                build.mkdir(parents=True)
                for name in ('src','vendor'):
                    if (wall.parent/name).exists():(root/name).symlink_to(wall.parent/name,target_is_directory=True)
                for f in wall.glob('*.py'):shutil.copy2(f,copy/f.name)
                for name in ('vendor','reference'):
                    if (wall/name).is_dir():(copy/name).symlink_to(wall/name,target_is_directory=True)
                for f in (wall/'build').glob('*.so'):
                    if not f.name.startswith('librans_a4_adaptive_'):(build/f.name).symlink_to(f)
                shutil.copytree(wall/'src_a4_adaptive',copy/'src_a4_adaptive')
                patch(copy,shared)
                root.rename(dest)
    if not os.environ.get('NVCC'):
        for v in ('/usr/local/cuda-12.2/bin/nvcc','/usr/local/cuda/bin/nvcc'):
            if Path(v).is_file():
                os.environ['NVCC']=v
                break
    return dest/'wall_sst'
