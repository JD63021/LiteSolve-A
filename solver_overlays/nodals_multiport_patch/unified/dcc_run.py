# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated steady centroid k-tau DCC runner. Shared native linear solvers and BCs.
No adaptive sampling, no BF3 bubble, no change to previously installed libraries.
"""
import json,os,time,math
from pathlib import Path
import numpy as np
from .dcc_assembly import Assembly,physical_cells,physical_pcd
from .dcc_geometry import trace
from .dcc_vtu import write_vtu

def dump(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)

def run(cfg):
    from native import Native,ElementParams
    from generalized_patches import Ports
    from named_mesh import exterior
    from wall_distance import evaluate
    from pressure_audit import check_pressure_shift
    root=Path(__file__).resolve().parents[1];out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if cfg.get('flow_model')!='rans' or cfg.get('time_scheme','steady')!='steady' or cfg.get('wall_sampling')!='centroid' or cfg.get('turbulence_model','ktau_sst')!='ktau_sst':raise ValueError('DCC validation supports steady k-tau and centroid only')
    if any(cfg.get(k,1.)!=1. for k in ('graddiv','supg','pspg')) or cfg.get('stabilization_metric','invariant')!='invariant' or cfg.get('stabilization_model','bazilevs')!='bazilevs':raise ValueError('DCC validation retains invariant Bazilevs, unit SUPG/PSPG/grad-div')
    if cfg.get('restart_checkpoint') or cfg.get('initialization','mesh')!='mesh':raise ValueError('DCC initial validation uses fresh mesh initialization')
    with np.load(cfg['mesh']) as f:m={k:f[k].copy() for k in f.files}
    X=np.ascontiguousarray(m['X'],dtype='f8');E=np.ascontiguousarray(m['E'],dtype='i4');n=len(X)
    if 'traction_faces' not in m:m['traction_faces']=m['wall_faces'].copy()
    if 'turbulence_wall_faces' not in m:m['turbulence_wall_faces']=m['traction_faces'].copy()
    if len(cfg['boundaries'])<3 or any(v['type'] not in ('velocity_inlet','pressure_outlet','wall_function') for v in cfg['boundaries'].values()):raise ValueError('DCC initial boundary types: velocity inlet, pressure outlet, physical wall')
    faces,owner=exterior(E);tags=np.full(len(faces),-1,'i1');lookup={tuple(f):i for i,f in enumerate(faces)}
    for tag,key in enumerate(('wall_faces','inlet_faces','outlet_faces')):
        ids=np.array([lookup[tuple(sorted(f))] for f in m[key]],dtype=int)
        if len(ids)==0 or len(np.unique(ids))!=len(ids) or np.any(tags[ids]>=0):raise ValueError('DCC exterior partition')
        tags[ids]=tag
    if np.any(tags<0):raise ValueError('DCC incomplete boundary')
    ports=Ports(cfg,m,X,E,faces,owner,tags);first=next(v for v in cfg['boundaries'].values() if v['type']=='velocity_inlet')
    ki=float(first['k']);ti=1/float(first['omega']);nu=float(cfg['nu']);rho=float(cfg.get('density',1.))
    if not math.isfinite(rho) or rho<=0:raise ValueError('Invalid fluid density')
    inlet=np.unique(m['inlet_faces']);wall=np.unique(m['wall_faces']);free=np.setdiff1d(np.arange(n),inlet);uf=np.concatenate([free+a*n for a in range(3)])
    fixedt=np.union1d(inlet,wall);freet=np.setdiff1d(np.arange(n),fixedt)
    bc,kbc,tbc=ports.inlet_values(np.zeros_like(X),ki,ti);bc=bc.T.copy().ravel();u=np.ascontiguousarray(m['initial_velocity'].T).ravel().copy();u[np.setdiff1d(np.arange(3*n),uf)]=bc[np.setdiff1d(np.arange(3*n),uf)]
    k=np.full(n,ki);k[inlet]=kbc[inlet];tau=np.full(n,ti);tau[inlet]=tbc[inlet];p=np.zeros(n)
    # Same current unified wall distance implementation, with the existing 4/27 rule.
    from .dcc_geometry import setup
    plan=setup(m);dist,off,di=evaluate(X,E,m['traction_faces'],plan.mask,light=True,threads=int(cfg['cpu_threads']),packed=True,formulation=0)
    asm=Assembly(m,nu,cfg['backend'],root/'build',dist,off,cfg.get('dcc_penalty',4.));g=asm.g
    print('DCC_GEOMETRY',json.dumps(asm.audit),flush=True);dump(out/'dcc_geometry.json',asm.audit)
    # DCC preserves the normal trace on any nonwall face. Check this
    # independently before reusing the original prescribed flux and PCD Robin.
    from .multiport import open_trace_plan, open_trace_audit
    open_plan=open_trace_plan(g,m)
    print('DCC_OPEN_TRACE_BASIS',open_plan['basis_max'],flush=True)
    U=u.reshape(3,n).T;U[free]-=np.einsum('nij,nj->ni',g.kernel[free],U[free]);u=np.ascontiguousarray(U.T).ravel();physical_pcd(g)
    # The existing Native class supplies only scalar BiCGStab and the unchanged
    # segregated SIMPLE or coupled solver. Its BF3 assembly is never called.
    os.environ['NODALS_BF3_MOMENTS']='full32_wall_split'
    lin=Native(X,E,plan.mask,ElementParams(nu,1.,1.,1.,0,0),cfg['backend'],dist,optimized=True,fast_interior=2,host_lean=True,host_threads=int(cfg['cpu_threads']),scalar_execution='mixed',nut_projection='baseline')
    load=ports.pressure_rhs(rho);nut=asm.scalar(u,k,tau,2)
    wden=np.bincount(g.W.ravel(),weights=np.repeat(g.area/3,3),minlength=n)
    def wall_target(ws):
        tb=tau.copy();num=np.bincount(g.W.ravel(),weights=np.repeat(g.area*np.log(np.maximum(ws[:,7],1e-8))/3,3),minlength=n)
        tb[wall]=np.exp(-num[wall]/wden[wall]);tb[inlet]=tbc[inlet];return tb
    def assemble():
        blocks,rhs,ws=asm.flow(u,nut,k);return blocks,rhs+load,ws
    def res(blocks,rhs):
        A,B,D,G,C=blocks;return np.linalg.norm((rhs-A@u-G@p)[uf]),np.linalg.norm(D@u-C@p)
    def scalar(mode,fixed,old):
        H,f=asm.scalar(u,k,tau,mode);M=H[fixed[0]][:,fixed[0]].tocsr();r=(f-H@fixed[1])[fixed[0]]
        y,it,rel=lin.bic(M,r,old[fixed[0]],cfg['scalar_rtol'],cfg['scalar_maxiter']);v=fixed[1].copy();v[fixed[0]]=y;return v,it,rel
    def diag(ws):
        U=u.reshape(3,n).T;d=trace(g,U,True);v=physical_cells(g,U);cent=v[g.owner].mean(1);ut=cent-np.sum(cent*g.normals,1)[:,None]*g.normals
        err=float(np.max(abs(ut-ws[:,:3])));d['centroid_sample_max_abs']=err
        if err>1e-9*max(1.,float(np.max(abs(U)))) or d['max_abs_vertex_un']>1e-9*max(1.,float(np.max(abs(U)))):raise RuntimeError('DCC physical velocity/centroid audit')
        d.update(open_trace_audit(g,open_plan,U));pd=ports.diagnostics(U,p,rho);qin=-sum(pd[z]['flow_m3_s'] for z in ports.inlets);qout=sum(pd[z]['flow_m3_s'] for z in ports.outlets)
        mean=lambda group:float(np.average([pd[z]['pressure_Pa'] for z in group],weights=[ports.groups[z][1].sum() for z in group]))
        d.update(yp=float(np.average(ws[:,6],weights=g.area)),yplus_min=float(ws[:,6].min()),yplus_max=float(ws[:,6].max()),dp=(mean(ports.inlets)-mean(ports.outlets))/rho,outlet_flux_error_pct=float(100*(qout/qin-1)),ports=pd)
        # Direct pressure/viscous normal traction plus modeled shear. This is not BF3 reaction recovery.
        J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);inv=np.linalg.inv(J);grad=np.concatenate([-inv.sum(1)[:,None,:],inv],axis=1)
        gu=np.einsum('eia,eib->eab',v[g.owner],grad[g.owner]);strain=gu+gu.transpose(0,2,1)-2./3*np.trace(gu,axis1=1,axis2=2)[:,None,None]*np.eye(3)
        pn=p[g.W].mean(1);vis=nu+nut[g.W].mean(1);normalstress=pn-vis*np.einsum('fi,fij,fj->f',g.normals,strain,g.normals);shear=ws[:,5,None]*ws[:,:3]
        wallkeys={tuple(sorted(f)):j for j,f in enumerate(g.W)};forces={}
        for name in ports.walls:
            if not cfg['boundaries'][name].get('monitor_traction',True):continue
            ii=np.array([wallkeys[tuple(sorted(f))] for f in m['patch_'+name]],int);a=g.area[ii]
            normal=rho*np.sum(a[:,None]*normalstress[ii,None]*g.normals[ii],axis=0);tangent=rho*np.sum(a[:,None]*shear[ii],axis=0)
            forces[name]=dict(area_m2=float(a.sum()),normal_direct_N=normal.tolist(),applied_shear_N=tangent.tolist(),direct_plus_shear_N=(normal+tangent).tolist(),mean_wall_shear_Pa=float(rho*np.average(np.linalg.norm(shear[ii],axis=1),weights=a)),centroid_yplus_mean=float(np.average(ws[ii,6],weights=a)),centroid_yplus_max=float(ws[ii,6].max()))
        d['wall_patches']=forces
        if 'section_nodes' in m:
            ids,tri,area,s,axis=m['section_nodes'],m['section_tri'],m['section_area'],m['section_s'],m['axis'];D=float(m['diameter']);ub=qin/area.sum();pm=np.sum(p[ids][:,tri].mean(2)*area,axis=1)/area.sum();q=np.sum((U@axis)[ids][:,tri].mean(2)*area,axis=1)/area.sum();sel=(s>=.4*s[-1])&(s<=.8*s[-1]);fpressure=2*D*(-np.polyfit(s[sel],pm[sel],1)[0])/ub**2;fw=8*np.average(shear@axis,weights=g.area)/ub**2;Re=ub*D/nu;moody=.02
            for _ in range(50):moody=1/(-2*np.log10(2.51/(Re*np.sqrt(moody))))**2
            d.update(f_wall=float(fw),f_pressure=float(fpressure),moody=float(moody),Re=float(Re),wall_friction_error_pct=float(100*(fw/moody-1)),developed_moody_pct=float(100*(fpressure/moody-1)),section_flux_error_pct=float(100*np.max(abs(q/ub-1))))
        return d
    def checkpoint(step,ws):
        U=u.reshape(3,n).T;tmp=out/'checkpoint.tmp.npz';np.savez(tmp,X=X,E=E,u=U,p=p,k=k,tau=tau,nut=nut,it=step,wall_normal='dcc',u_physical_cells=physical_cells(g,U),dcc_penalty=asm.penalty,wall_states=ws);tmp.replace(out/'checkpoint.npz')
        if cfg.get('vtu_every',0):write_vtu(out/'vtu'/f'flow_{step:06d}.vtu',X,E,U,p,k,tau,nut,g.owner,g.opp,g.normals,False,dcc_plan=g)
    history=[];base=None;converged=False;start=time.perf_counter();ur=float(cfg['relaxation']);fr=float(cfg.get('flow_relaxation',ur));steps=int(cfg['outer_maxiter']);last=None
    cp_every=int(cfg.get('checkpoint_every',50))
    if steps<1 or int(cfg.get('report_every',10))<1:raise ValueError('Invalid outer/report count')
    for step in range(1,steps+1):
        tic=time.perf_counter();blocks,rhs,ws=assemble();tb=wall_target(ws);tau[fixedt]=tb[fixedt]
        if base is None:
            check_pressure_shift(blocks,uf,ports,cfg,out)
            A,B,D,G,C=blocks;us=max(float(np.linalg.norm(bc.reshape(3,n).T,axis=1).max()),1e-12);sc=np.full(3*n,us);r0,r1=res(blocks,rhs);base=(max(r0,1e-3*np.linalg.norm((abs(A)@sc)[uf]),1e-30),max(r1,1e-3*np.linalg.norm(abs(D)@sc),1e-30));print('NONLINEAR_RESIDUAL_SCALE',base,flush=True)
        local=tuple(max(float(v),1e-14) for v in res(blocks,rhs));lin._unified_nut=nut
        uv,pv,h=lin.simple(blocks,rhs,bc,uf,u,p,cfg,local if cfg.get('simple_normalization')=='local' else base);y=bc.copy();y[uf]=uv;change=np.linalg.norm(np.r_[y-u,pv-p])/max(np.linalg.norm(np.r_[y,pv]),1e-30);u+=fr*(y-u);p+=fr*(pv-p)
        kb=np.zeros(n);kb[inlet]=kbc[inlet];ky,kit,kr=scalar(0,(free,kb),k);negk=int((ky<1e-12).sum());ky=np.maximum(ky,1e-12);kc=np.linalg.norm(ky-k)/max(np.linalg.norm(k),1e-30);k+=ur*(ky-k);k[inlet]=kbc[inlet]
        tb0=np.zeros(n);tb0[fixedt]=tb[fixedt];ty,tit,tr=scalar(1,(freet,tb0),tau);negt=int((ty<1e-8).sum());ty=np.clip(ty,np.maximum(1e-8,tau/2),np.minimum(1e4,tau*2));ty[fixedt]=tb[fixedt];tc=np.linalg.norm(ty-tau)/max(np.linalg.norm(tau),1e-30);tau+=ur*(ty-tau);tau[inlet]=tbc[inlet];nut+=ur*(asm.scalar(u,k,tau,2)-nut)
        if not np.isfinite(np.r_[u,p,k,tau,nut]).all():raise RuntimeError('Nonfinite DCC RANS')
        row=dict(it=step,flow_change=float(change),k_change=float(kc),tau_change=float(tc),k_iterations=kit,tau_iterations=tit,k_true_rtol=float(kr),tau_true_rtol=float(tr),negative_k=negk,negative_tau=negt,pcg=sum(v['pcg'] for v in h),pressure_misses=sum(v['miss'] for v in h))
        row.update({key:h[-1][key] for key in ('linear_solver','fgmres_iterations','fgmres_true_relative','linear_converged','schur','factorization') if key in h[-1]})
        row['production_seconds']=time.perf_counter()-tic
        report=step==1 or step==steps or step%cfg.get('report_every',10)==0 or max(change,kc,tc)<cfg['outer_rtol'] or (cp_every>0 and step%cp_every==0)
        if report:
            b2,f2,w2=assemble();rm,rc=res(b2,f2);last=diag(w2);row.update(last,nonlinear_mom=float(rm/base[0]),nonlinear_cont=float(rc/base[1]),nonlinear_mom_abs=float(rm),nonlinear_cont_abs=float(rc));print(f'DCC outer={step} mom={rm/base[0]:.3e} cont={rc/base[1]:.3e} dP={last["dp"]:.8g} y+={last["yp"]:.3f} max_un={last["max_abs_vertex_un"]:.3e}',flush=True)
            converged=step>=20 and max(change,kc,tc)<cfg['outer_rtol'] and max(rm/base[0],rc/base[1])<=cfg['global_rtol']
            if converged or step==steps or (cp_every>0 and step%cp_every==0):checkpoint(step,w2)
        history.append(row);dump(out/'history.json',history)
        if converged:break
    result=dict(backend=cfg['backend'],wall_normal='dcc',wall_sampling='centroid',dcc_penalty=asm.penalty,converged=bool(converged),steps=step,nodes=n,tets=len(E),total_fgmres=sum(v.get('fgmres_iterations',0) for v in history),seconds=time.perf_counter()-start,final_mom_rtol=history[-1]['nonlinear_mom'],final_cont_rtol=history[-1]['nonlinear_cont'],**last,**di)
    result.update(static_B_hits=asm.static_B_hits,static_B_max_rel=asm.static_B_max_rel)
    dump(out/'result.json',result);print('DCC_RESULT',json.dumps(result),flush=True);return 0 if converged else 3
