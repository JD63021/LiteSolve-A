# SPDX-License-Identifier: GPL-3.0-or-later
"""Constant-step BDF1/BDF2 laminar pipe and named-boundary runner.
The assembled coupled solver is unchanged apart from explicit PSPG history RHS
and temporal PCD mass. Native TGV monolithic AMG remains a separate backend.
"""
import json,os,time,csv
from pathlib import Path
from xml.etree.ElementTree import Element,SubElement,ElementTree
import numpy as np
from .transient_assembly import Assembly,bdf_coefficients
from .coupled import CoupledSolver
ROOT=Path(__file__).resolve().parents[1]

def atomic_json(path,d):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');temp.replace(path)

def residual(blocks,f,g,uf,u,p):
    A,_,D,G,C=blocks
    return (f-A@u-G@p)[uf],g-D@u+C@p

def block_scale(blocks,f,g,uf,u,p,bc):
    A,_,D,G,C=blocks;rm,rc=residual(blocks,f,g,uf,u,p)
    U=max(float(np.linalg.norm(bc.reshape(3,-1).T,axis=1).max()),1e-12)
    v=np.full(len(u),U)
    return (max(float(np.linalg.norm(rm)),1e-3*float(np.linalg.norm((abs(A)@v)[uf])),1e-30),max(float(np.linalg.norm(rc)),1e-3*float(np.linalg.norm(abs(D)@v)),1e-30))

def march(ass,solver,cfg,bc,uf,load,mesh,accepted,initial=None):
    """Return last accepted state. Any failed Picard step raises, no history shift."""
    n=ass.n;dt=float(cfg['dt']);steps=int(cfg['n_steps']);scheme=cfg['time_scheme']
    tol=float(cfg.get('picard_rtol',1e-3));cap=int(cfg.get('picard_maxiter',25));atol=float(cfg.get('picard_atol',1e-10));relax=float(cfg.get('transient_relaxation',1.))
    if not np.isfinite([dt,tol,atol,relax]).all() or dt<=0 or steps<1 or not 0<tol<1 or atol<0 or cap<1 or not 0<relax<=1:raise ValueError('invalid transient controls')
    if cfg.get('allow_linear_miss',False):raise ValueError('Transient steps cannot accept missed FGMRES solves')
    old=np.zeros(3*n) if initial is None else np.asarray(initial,dtype=np.float64).copy();older=old.copy();p=np.zeros(n)
    fixed=np.setdiff1d(np.arange(3*n),uf);scales=None;start=time.perf_counter()
    for step in range(1,steps+1):
        t=time.perf_counter();alpha,hist,order=bdf_coefficients(scheme,step,dt,old,older)
        u=old.copy();u[fixed]=bc[fixed];p=p.copy()
        def assemble(v):
            blocks,f,g=ass.assemble(v,hist,cfg,alpha,1/dt);return blocks,f+load,g
        blocks,f,g=assemble(u)
        if scales is None:
            scales=block_scale(blocks,f,g,uf,u,p,bc)
        def norm_at(bb,ff,gg,uu,pp):
            a,b=residual(bb,ff,gg,uf,uu,pp);return (float(np.linalg.norm(a)/scales[0]),float(np.linalg.norm(b)/scales[1]))
        mom,cont=norm_at(blocks,f,g,u,p);r0=float(np.hypot(mom,cont));target=max(atol,tol*r0)
        fg=0;worst=0.;pcgM=pcgK=0;pic=0;rn=r0
        while rn>target and pic<cap:
            pic+=1
            uv,pv,h=solver.solve(blocks,f,bc,uf,u,p,cfg,scales,mesh,continuity_rhs=g,alpha=alpha)
            info=h[-1];fg+=int(info['fgmres_iterations']);worst=max(worst,float(info['fgmres_true_relative']))
            pcgM+=info.get('pcd_aux_pcg',{}).get('mass_total_it',0);pcgK+=info.get('pcd_aux_pcg',{}).get('laplacian_total_it',0)
            if not info['linear_converged']:raise RuntimeError(f'step {step}: linear miss at Picard {pic}')
            u[uf]+=relax*(uv-u[uf]);p+=relax*(pv-p);u[fixed]=bc[fixed]
            blocks,f,g=assemble(u);mom,cont=norm_at(blocks,f,g,u,p);rn=float(np.hypot(mom,cont))
            if not np.isfinite(rn):raise RuntimeError(f'nonfinite step {step}')
            if cfg.get('verbose_picard',False):print(f'PICARD step={step} it={pic} FG={info["fgmres_iterations"]} rel={rn/max(r0,1e-30):.6e}',flush=True)
        if rn>target:raise RuntimeError(f'STEP_REJECTED step={step} time={step*dt:g} picard={pic} residual={rn:.6e} target={target:.6e}; no time history advanced')
        row=dict(it=step,time=step*dt,dt=dt,bdf_order=order,alpha=alpha,picard_iterations=pic,fgmres_iterations=fg,worst_linear_relative=worst,nonlinear_mom=mom,nonlinear_cont=cont,step_r0=r0,step_r=rn,step_rel=rn/max(r0,1e-30),step_target=target,linear_converged=True,mass_pcg=pcgM,laplacian_pcg=pcgK,seconds=time.perf_counter()-t,velocity_change=float(np.linalg.norm(u-old)/max(np.linalg.norm(u),1e-30)),pspg_history_norm=float(np.linalg.norm(g)))
        accepted(row,u,p,old,older)
        print(f'TRANSIENT_STEP {step}/{steps} t={step*dt:g} BDF{order} Pic={pic} FG={fg} rel={row["step_rel"]:.6e} mom={mom:.3e} cont={cont:.3e} dp_Pa={row.get("dp",0):.8g} flux%={row.get("outlet_flux_error_pct",0):+.4e} s={row["seconds"]:.4f}',flush=True)
        older,old=old,u.copy()
    return old,p,time.perf_counter()-start

def steady_audit(ass,cfg,u,uf,ports,out):
    """Check alpha=0/invdt=0 against the user's actual inherited steady C++ assembler."""
    from native import Native,ElementParams
    from formulation import formulation_mode
    form=formulation_mode(cfg)
    if form!=0:raise ValueError('Transient path uses invariant Bazilevs formulation')
    os.environ['NODALS_BF3_MOMENTS']='full32_wall_split'
    n=ass.n;zero=np.zeros(n)
    base=Native(ass.X,ass.E,np.zeros(len(ass.E),np.int32),ElementParams(cfg['nu'],cfg['graddiv'],cfg['supg'],cfg['pspg'],0,form),cfg['backend'],zero,optimized=True,fast_interior=2,amg_refresh='cached',host_lean=True,host_threads=cfg.get('host_threads',1))
    # Use nonzero wind across the domain, not just a vanishing initial velocity.
    rng=np.random.default_rng(17);wind=u+0.07*max(np.max(abs(u)),1e-3)*rng.standard_normal(len(u))
    bb,ff,_=base.flow(wind,zero,zero);aa,f,g=ass.assemble(wind,np.zeros_like(wind),cfg,0.,0.)
    err={key:float(np.linalg.norm((x-y).data)/max(np.linalg.norm(y.data),1e-30)) for key,x,y in zip(('A','B','D','G','C'),aa,bb)}
    err['steady_momentum_rhs_abs']=float(np.linalg.norm(f-ff));err['steady_continuity_rhs_abs']=float(np.linalg.norm(g))
    atomic_json(out/'transient_steady_audit.json',err);print('TRANSIENT_STEADY_PARITY',err,flush=True)
    if max(err.values())>float(cfg.get('steady_assembly_audit_tol',1e-7)):raise RuntimeError('Transient zero-time assembly does not match steady NodalS; inspect transient_steady_audit.json')


def run(cfg):
    # Called only by run_unified worker, which has set OpenMP, CUDA and Ports.
    from laminar_boundary import prepare_laminar
    from laminar_vtu import write_vtu
    from pressure_audit import check_pressure_shift
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if cfg['flow_model']!='laminar' or cfg['flow_solver']!='fgmres' or cfg.get('bf3',False):raise ValueError('transient validation supports laminar strong no-slip coupled only')
    if cfg.get('restart_checkpoint'):raise ValueError('Transient checkpoint restart not yet implemented')
    if cfg.get('transient_initial','rest')!='rest':raise ValueError('Only rest with imposed inlet at t=0+ is supported by this validation runner')
    if any(b['type'] not in ('no_slip','velocity_inlet','pressure_outlet') for b in cfg['boundaries'].values()):raise ValueError('Unsupported transient boundary type')
    with np.load(cfg['mesh']) as f:mesh={k:f[k] for k in f.files}
    geo=prepare_laminar(cfg,mesh);X,E=geo['X'],geo['E'];uf=geo['uf'];n=len(X);bc=np.ascontiguousarray(geo['bc'].T.ravel());ports=geo['ports'];rho=float(cfg.get('density',1.));load=ports.pressure_rhs(rho)
    ass=Assembly(X,E,cfg['backend'],ROOT/'build');fast=cfg.get('transient_backend','assembled')=='fast_mono';solver=None if fast else CoupledSolver(cfg['backend'],ROOT/'build');history=[];frames=[]
    def pvd():
        tree=Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian');c=SubElement(tree,'Collection')
        for t,fn in frames:SubElement(c,'DataSet',timestep=str(t),group='',part='0',file=fn)
        tmp=out/'flow.pvd.tmp';ElementTree(tree).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(out/'flow.pvd')
    def frame(step,t,u,p):
        fn=f'vtu/flow_{step:06d}.vtu';(out/'vtu').mkdir(exist_ok=True);write_vtu(out/fn,X,E,u.reshape(3,n).T,p,rho);frames.append((t,fn));pvd()
    def accept(row,u,p,old,older):
        step=row['it'];v=u.reshape(3,n).T;pd=ports.diagnostics(v,p,rho);qin=-sum(pd[k]['flow_m3_s'] for k in ports.inlets);qout=sum(pd[k]['flow_m3_s'] for k in ports.outlets)
        def mean(group):return float(np.average([pd[k]['pressure_Pa'] for k in group],weights=[ports.groups[k][1].sum() for k in group]))
        row.update(ports=pd,dp=mean(ports.inlets)-mean(ports.outlets),outlet_flux_error_pct=100*(qout/qin-1))
        if 'section_nodes' in mesh:
            ids=mesh['section_nodes'];tri=mesh['section_tri'];area=mesh['section_area'];s=mesh['section_s'];axis=mesh['axis'];ub=qin/area.sum();um=np.sum((v@axis)[ids][:,tri].mean(2)*area,axis=1)/area.sum();pm=np.sum(p[ids][:,tri].mean(2)*area,axis=1)/area.sum();sel=(s>=.4*s[-1])&(s<=.8*s[-1]);plane=X[ids[len(ids)//2]];rad=np.linalg.norm(plane-plane.mean(0),axis=1);actual=(v@axis)[ids[len(ids)//2]]
            row.update(bulk=ub,center_bulk=float(actual[np.argmin(rad)]/ub),developed_pressure_gradient=float(-np.polyfit(s[sel],pm[sel],1)[0]*rho),section_flux_max_pct=float(100*np.max(abs(um/ub-1))))
        history.append(row);atomic_json(out/'history.json',history)
        csvrows=[{k:v for k,v in d.items() if not isinstance(v,dict)} for d in history];tmp=out/'history.csv.tmp'
        with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
        tmp.replace(out/'history.csv')
        # Save only accepted time levels. This includes the two BDF histories for future restart support.
        tmp=out/'checkpoint.tmp.npz';np.savez(tmp,X=X,E=E,u=v,p=p,u_previous=old.reshape(3,n).T,u_older=older.reshape(3,n).T,it=step,time=row['time'],dt=row['dt'],bdf_order=row['bdf_order'],nut=np.zeros(n));tmp.replace(out/'checkpoint.npz')
        every=int(cfg.get('vtu_every',1))
        if every>0 and (step%every==0 or step==cfg['n_steps']):frame(step,row['time'],u,p)
    print('TRANSIENT_CONFIG',dict(backend=cfg['backend'],scheme=cfg['time_scheme'],dt=cfg['dt'],steps=cfg['n_steps'],nodes=n,tets=len(E),initial='rest; plug trace applied at t=0+',schur=cfg['schur'],cleanup=cfg.get('pcd_cleanup',False)),flush=True)
    try:
        if cfg.get('audit_steady_assembly',True):steady_audit(ass,cfg,bc,uf,ports,out)
        dt=float(cfg['dt']);blocks,initial_f,initial_g=ass.assemble(bc,np.zeros(3*n),cfg,1/dt,1/dt);check_pressure_shift(blocks,uf,ports,cfg,out)
        if int(cfg.get('vtu_every',1))>0:frame(0,0.,np.zeros(3*n),np.zeros(n))
        if fast:
            from .fast_tgv.named import integrate
            if cfg.get('schur','simple')!='simple' or cfg.get('pcd_cleanup',False):raise ValueError('fast_mono has no pressure Schur or PCD: select --schur simple without cleanup')
            if cfg.get('transient_relaxation',1.)!=1.:raise ValueError('fast_mono uses unrelaxed Picard correction')
            # One reference assembly for the SAME fixed block scales as the assembled transient route.
            scales=block_scale(blocks,initial_f+load,initial_g,uf,bc,np.zeros(n),bc)
            del blocks,initial_f,initial_g;ass.close()
            u,p,elapsed=integrate(X,E,bc,uf,load,cfg,scales,accept)
        else:u,p,elapsed=march(ass,solver,cfg,bc,uf,load,mesh,accept)
        d=dict(history[-1],converged=True,steps=len(history),nodes=n,tets=len(E),seconds=elapsed,total_fgmres=sum(r['fgmres_iterations'] for r in history),total_picard=sum(r['picard_iterations'] for r in history),total_mass_pcg=sum(r['mass_pcg'] for r in history),total_laplacian_pcg=sum(r['laplacian_pcg'] for r in history))
        atomic_json(out/'result.json',d);return 0
    except Exception as exc:
        atomic_json(out/'failure.json',dict(converged=False,accepted_steps=len(history),last_accepted_time=history[-1]['time'] if history else 0.,error=str(exc)));raise
    finally:ass.close()
