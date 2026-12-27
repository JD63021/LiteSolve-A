# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the named fast monolithic path against the independent direct solve.
Includes nonzero natural traction, exact strong BC, BDF1/BDF2, and all smoothers.
"""
import os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_transient import fixture,Direct
from unified.transient_assembly import Assembly,bdf_coefficients
from unified.transient import march,block_scale,residual
from unified.fast_tgv import backend as fast
from unified.fast_tgv.named import integrate

def main():
    backend=os.getenv('TEST_BACKEND','cpu');cpu=backend=='cpu'
    lib=fast.compile_code(cpu)
    mesh,bc,uf=fixture(4);n=len(mesh['X']);X=mesh['X'];E=mesh['E'];ass=Assembly(X,E,backend,ROOT/'build');X,E=ass.X,ass.E
    # A natural total-traction outlet at nonzero physical pressure. In this
    # fixture x=2 is the outlet and +x is its outward normal. Units rho=1.
    f=mesh['outlet_faces'];area=np.linalg.norm(np.cross(X[f[:,1]]-X[f[:,0]],X[f[:,2]]-X[f[:,0]]),axis=1)/2
    load=np.zeros((n,3));np.add.at(load[:,0],f.ravel(),np.repeat(-.07*area/3,3));load=load.T.ravel()
    cfg=dict(nu=.1,graddiv=1.,supg=1.,pspg=1.,dt=.5,n_steps=3,picard_rtol=1e-3,picard_atol=1e-10,picard_maxiter=25,fgmres_rtol=1e-3,fgmres_maxiter=240,fast_restart=24,backend=backend,fast_terminal_nodes=8,fast_audit=True)
    for scheme in ('bdf1','bdf2'):
        cfg['time_scheme']=scheme;ref=[]
        march(ass,Direct(),cfg,bc,uf,load,mesh,lambda r,u,p,*_:ref.append((u.copy(),p.copy())))
        blocks,b,g=ass.assemble(bc,np.zeros(3*n),cfg,1/cfg['dt'],1/cfg['dt']);scales=block_scale(blocks,b+load,g,uf,bc,np.zeros(n),bc)
        for sm in ('point','block','asm'):
            cfg['fast_smoother']=sm;records=[]
            def accept(row,u,p,old,older):
                # Independent FP64 weak residual of the physical operator
                # (the resident TGV path stores FP32 geometry and corrections).
                alpha,hist,_=bdf_coefficients(scheme,row['it'],cfg['dt'],old,older)
                blocks,b,g=ass.assemble(u,hist,cfg,alpha,1/cfg['dt']);rr=residual(blocks,b+load,g,uf,u,p)
                independent=np.hypot(np.linalg.norm(rr[0])/scales[0],np.linalg.norm(rr[1])/scales[1]);
                assert abs(independent-row['step_r'])<5e-6,(independent,row['step_r'])
                assert independent<=row['step_target']+5e-6,(independent,row['step_target'])
                records.append((u.copy(),p.copy()))
            integrate(X,E,bc,uf,load,cfg,scales,accept,lib=lib)
            errs=[max(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30) for a,b in zip(x,y)) for x,y in zip(records,ref)]
            assert len(records)==3 and max(errs)<2e-3,(scheme,sm,errs)
            print('FAST_NAMED_PASS',backend,scheme,sm,'max relative field error',max(errs),flush=True)
    # Rejection guard: impossible Picard tolerance with only one correction.
    rejected=[]
    try:
        integrate(X,E,bc,uf,load,dict(cfg,fast_smoother='block',n_steps=1,picard_maxiter=1,picard_rtol=1e-12),scales,lambda *a:rejected.append(a),lib=lib)
    except RuntimeError as e:
        if 'step not accepted' not in str(e):raise
    else:raise AssertionError('failed step was accepted')
    assert not rejected
    ass.close();print('FAST_NAMED_REJECTION_PASS',backend,flush=True)
if __name__=='__main__':main()
