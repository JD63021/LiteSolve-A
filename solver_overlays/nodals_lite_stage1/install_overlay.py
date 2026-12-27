#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Apply only to a separate checkout of the audited generalized CPU commit."""
from pathlib import Path
import sys,shutil,subprocess
ROOT=Path(__file__).resolve().parent
BASE='40ca5a93f2597898e6038654517e6be8386dc75d'

def main():
    if len(sys.argv)!=2:raise SystemExit('usage: install_overlay.py /path/to/isolated/NodalS-checkout')
    repo=Path(sys.argv[1]).resolve();dst=repo/'turbulence/nodals_lite'
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=BASE:raise SystemExit('Wrong base commit: '+BASE)
    if (dst/'unified').exists():raise SystemExit('Overlay already installed; use a fresh checkout')
    # All source transformations are checked before writing any changes.
    changes={}
    def edit(name,old,new):
        p=dst/name;s=changes.get(p,p.read_text());n=s.count(old)
        if n!=1:raise RuntimeError(f'Expected exactly one anchor in {name}, found {n}: {old[:80]}')
        changes[p]=s.replace(old,new,1)
    lam='RUN_GENERALIZED_CPU_LAMINAR.py';rans='RUN_GENERALIZED_CPU_FLOW.py'
    edit(lam,"cfg.get('backend')!='cpu' or cfg.get('flow_model')", "cfg.get('backend') not in ('cpu','gpu') or cfg.get('flow_model')")
    edit(lam,"0,form),'cpu',zero,optimized=True", "0,form),cfg['backend'],zero,optimized=True")
    edit(lam,"        history.append(row);atomic", "        row.update({key:h[-1][key] for key in ('linear_solver','fgmres_iterations','fgmres_true_relative','linear_converged','schur','factorization') if key in h[-1]})\n        history.append(row);atomic")
    edit(rans,"cfg.get('backend')!='cpu' or cfg.get('turbulence_model'", "cfg.get('backend') not in ('cpu','gpu') or cfg.get('turbulence_model'")
    edit(rans,"phys,turb,patch_ids,patch_names,_=configure(m,wf,we,wo,mask,bf)","phys,turb,patch_ids,patch_names,mask=configure(m,wf,we,wo,mask,bf)")
    edit(rans,"        cycle_timings.append(dict(step=step,", "        row.update({key:h[-1][key] for key in ('linear_solver','fgmres_iterations','fgmres_true_relative','linear_converged','schur','factorization') if key in h[-1]})\n        cycle_timings.append(dict(step=step,")
    # The FGMRES route owns its AMG hierarchy instead of setting native.amg.
    edit(rans,"amg_levels=native.pmis_levels if native.pmis_active else [a.shape[0] for a in native.amg.A]", "amg_levels=([a.shape[0] for a in native._unified_solver.splan.A] if hasattr(native,'_unified_solver') else (native.pmis_levels if native.pmis_active else [a.shape[0] for a in native.amg.A]))")
    # CUDA adaptive state upload: port the isolated A4 device-state hook to the
    # generalized CPU branch's existing wall_evaluate entry point. CPU path unchanged.
    header='src/tet_assembly.hpp'
    edit(header,'AD WallState wall_evaluate(Request r,const Work&w,int e,int f){', '''#if defined(NODALS_GPU_ADAPTIVE) && defined(__CUDACC__)
static_assert(sizeof(WallState)==8*sizeof(double),"Adaptive state ABI mismatch");
static __device__ const int* unified_wall_idx=nullptr;
static __device__ const WallState* unified_wall_states=nullptr;
static __device__ int unified_wall_count=0;
inline int gpu_adaptive_set(int ni,const int*idx,int ns,const WallState*states){
 static int* di=nullptr;static WallState* ds=nullptr;static int nold=0,sold=0;
 if(ni<=0||ns<=0||!idx||!states)return -1;
 for(int i=0;i<ni;++i)if(idx[i]<-1||idx[i]>=ns)return -2;
 if(ni!=nold||ns!=sold){
  if(di)cudaFree(di);if(ds)cudaFree(ds);di=nullptr;ds=nullptr;nold=sold=0;
  auto z=cudaMalloc((void**)&di,ni*sizeof(int));if(z!=cudaSuccess)return int(z);
  z=cudaMalloc((void**)&ds,ns*sizeof(WallState));if(z!=cudaSuccess)return int(z);
  nold=ni;sold=ns;
 }
 auto z=cudaMemcpy(di,idx,ni*sizeof(int),cudaMemcpyHostToDevice);if(z!=cudaSuccess)return int(z);
 z=cudaMemcpy(ds,states,ns*sizeof(WallState),cudaMemcpyHostToDevice);if(z!=cudaSuccess)return int(z);
 z=cudaMemcpyToSymbol(unified_wall_idx,&di,sizeof(di));if(z!=cudaSuccess)return int(z);
 z=cudaMemcpyToSymbol(unified_wall_states,&ds,sizeof(ds));if(z!=cudaSuccess)return int(z);
 return int(cudaMemcpyToSymbol(unified_wall_count,&ni,sizeof(ni)));
}
#endif
AD WallState wall_evaluate(Request r,const Work&w,int e,int f){''')
    edit(header,''' WallState s{};
#if defined(NODALS_CPU_ADAPTIVE) && !defined(__CUDACC__)''',''' WallState s{};
#if defined(NODALS_GPU_ADAPTIVE) && defined(__CUDA_ARCH__)
 if(unified_wall_idx&&unified_wall_states){int j=4*e+w.opp[f];if(unified_wall_count!=4*r.ne||j<0||unified_wall_idx[j]<0){fail(r.err);return s;}s=unified_wall_states[unified_wall_idx[j]];}else
#endif
#if defined(NODALS_CPU_ADAPTIVE) && !defined(__CUDACC__)''')
    edit('src/rans_native.cpp','extern "C" int rans_formulation_abi(){return 1;}','''extern "C" int rans_formulation_abi(){return 1;}
#if defined(NODALS_GPU_ADAPTIVE) && defined(__CUDACC__)
extern "C" int rans_a4_adaptive_set(int ni,const int*idx,int ns,const tet::WallState*states){return tet::gpu_adaptive_set(ni,idx,ns,states);}
#endif''')
    for p,s in changes.items():p.write_text(s)
    shutil.copytree(ROOT/'unified',dst/'unified',ignore=shutil.ignore_patterns('__pycache__'))
    for fn in ('run_unified.py','prepare_cases.py','post_unified.py','BUILD_UNIFIED.sh'):
        shutil.copy2(ROOT/fn,dst/fn)
    (dst/'tests_unified').mkdir();shutil.copy2(ROOT/'tests/test_coupled.py',dst/'tests_unified/test_coupled.py')
    shutil.copy2(ROOT/'README.md',dst/'UNIFIED_STAGE1.md')
    print('Overlay installed at',dst,'\nExisting online branches unchanged. Base:',BASE)
if __name__=='__main__':main()
