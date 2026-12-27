#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent checkpoint diagnostics for the coarse validation cases."""
from pathlib import Path
import argparse,json
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('run',nargs='?',type=Path);p.add_argument('--prefix',default='');a=p.parse_args()
    r=a.run
    if r is None:
        runs=[p for p in (ROOT/'results_unified').glob(a.prefix+'*') if (p/'checkpoint.npz').exists()]
        if not runs:raise SystemExit('No checkpoint in results_unified')
        r=max(runs,key=lambda p:p.stat().st_mtime)
    print('RUN',r);cfg=json.loads((r/'case.json').read_text());result=json.loads((r/'result.json').read_text()) if (r/'result.json').exists() else {}
    print('converged=',result.get('converged','not finished'));print('solver',cfg.get('flow_solver'),cfg.get('schur'),cfg.get('factorization'),cfg.get('backend'))
    with np.load(r/'checkpoint.npz') as f:U=f['u'];P=f['p'];step=int(f['it'])
    with np.load(cfg['mesh']) as f:m={k:f[k] for k in f.files}
    import sys;sys.path.insert(0,str(ROOT/'generalized_cpu'));from named_mesh import exterior;from generalized_patches import Ports
    X,E=m['X'],m['E'];F,owner=exterior(E);ix={tuple(v):i for i,v in enumerate(F)};tags=np.full(len(F),-1,np.int8)
    for tag,key in enumerate(('wall_faces','inlet_faces','outlet_faces')):tags[[ix[tuple(sorted(v))] for v in m[key]]]=tag
    ports=Ports(cfg,m,X,E,F,owner,tags);d=ports.diagnostics(U,P,float(cfg.get('density',1.)))
    qin=-sum(d[k]['flow_m3_s'] for k in ports.inlets);qout=sum(d[k]['flow_m3_s'] for k in ports.outlets)
    print('step=',step,'nodes=',len(X),'tets=',len(E));print('port diagnostics',json.dumps(d,indent=2));print('flux imbalance %',100*(qout/qin-1))
    if 'section_nodes' in m:
        ids=m['section_nodes'];tri=m['section_tri'];area=m['section_area'];s=m['section_s'];axis=m['axis'];D=float(m['diameter']);rho=float(cfg.get('density',1.));nu=float(cfg['nu']);ub=qin/area.sum();pm=np.sum(P[ids][:,tri].mean(2)*area,axis=1)/area.sum();um=np.sum((U@axis)[ids][:,tri].mean(2)*area,axis=1)/area.sum();sel=(s>=.4*s[-1])&(s<=.8*s[-1]);grad=-np.polyfit(s[sel],pm[sel],1)[0]*rho
        print('Ub=',ub,'Re=',ub*D/nu,'developed dp/dL [Pa/m]=',grad,'section flux max %=',100*np.max(abs(um/ub-1)))
        if cfg['flow_model']=='laminar':
            ref=32*rho*nu*ub/D**2
            # Sample developed sections; use actual bulk velocity and cylindrical axis.
            plane=X[ids[len(ids)//2]];rad=np.linalg.norm(plane-plane.mean(0),axis=1);target=2*ub*(1-(2*rad/D)**2);actual=(U@axis)[ids[len(ids)//2]]
            print('HP pressure gradient reference=',ref,'error %=',100*(grad/ref-1),'center/bulk=',actual[np.argmin(rad)]/ub,'profile nodal L2 %=',100*np.linalg.norm(actual-target)/np.linalg.norm(target))
        else:
            re=ub*D/nu;moody=.02
            for _ in range(50):moody=1/(-2*np.log10(2.51/(re*np.sqrt(moody))))**2
            fr=2*D*grad/(rho*ub**2);print('Moody pressure=',fr,'smooth Colebrook=',moody,'error %=',100*(fr/moody-1))
    if (r/'history.json').exists():
        h=json.loads((r/'history.json').read_text());last=h[-1];print('last residuals',{k:last.get(k) for k in ('nonlinear_mom','nonlinear_cont','fgmres_true_relative','fgmres_iterations','linear_converged')});print('total FGMRES=',sum(row.get('fgmres_iterations',0) for row in h))
    vtu=sorted((r/'vtu').glob('*.vtu'))
    if vtu:print('VTU',vtu[-1])
if __name__=='__main__':main()
