# SPDX-License-Identifier: GPL-3.0-or-later
"""Enayet bend benchmark. Run as a worker, separate from Qt."""
from pathlib import Path
import sys,os,json,math
import numpy as np
from .unified_core import configure,group_faces,read,write,audit_mesh
from .pipe_500d import resident_mesh
from .enayet_grid import structured,gmsh_mesh,geometry
from .solver_adapter import write_mesh_vtu
ID='enayet_bend_90'
NU=2.3256e-5
U=43000*NU
f=.022
for _ in range(60):f=(-2*math.log10(2.51/(43000*math.sqrt(f))))**-2
VIS=NU/(U*math.sqrt(f/8))
DEFAULT=dict(method='structured',height=4*50*VIS/math.cos(math.pi/12),circ=12,radial=5,up=6,bend=12,down=9,cap=1000000,
             bulk=.16,surface=.13,layers=1,ratio=1.2,smoothing=6)
RUN=dict(gpu=1,threads=16,outer=2500,checkpoint=50,vtu=500,tau_floor_s=1e-12,integrated_budget=False,outer_tol=1e-5,global_tol=1e-3)
def build(folder,r):
    if not 0<r['height']<.5:raise ValueError('Use a wall height below 0.5 m')
    quads=None
    if r['method']=='ogrid':
        from .enayet_ogrid import ogrid,parent_hexes
        X,E,F,extra,quads=ogrid(r)
    elif r['method']=='hybrid':
        from .enayet_hybrid import hybrid
        X,E,F,extra=hybrid(r)
    elif r['method']=='structured':
        X,E,F,extra=structured(r)
    elif r['method']=='gmsh':
        X,E,F,extra=gmsh_mesh(r,folder)
    else:raise ValueError('Unknown Enayet mesh method')
    E,F,audit=audit_mesh(X,E,F)
    if abs(audit['volume_m3']/(math.pi/4*(20+2.8*math.pi/2))-1)>.12:raise ValueError('Excessive geometry error. Refine the surface.')
    a,radius=geometry(X)
    wall=np.zeros(len(X),bool);wall[F['wall']]=True
    profile=np.maximum(1-2*radius,0)**(1/7);profile[wall]=0
    inlet=F['inlet'];A,B,C=X[inlet].transpose(1,0,2);area=np.linalg.norm(np.cross(B-A,C-A),axis=1)/2
    scale=U/np.average(profile[inlet].mean(1),weights=area)
    init=scale*profile[:,None]*np.column_stack((np.cos(a),np.sin(a),np.zeros(len(a))))
    vel=np.zeros_like(init);vel[inlet]=init[inlet]
    if not np.allclose(X[inlet,0],-5) or not np.allclose(X[F['outlet'],1],17.8):raise ValueError('Port planes changed')
    k=.00375*U**2
    groups,bcs=group_faces(F,{key:key for key in F},dict(inlet=dict(type='inlet',speed=U,k=k,omega=k**.5/(.09**.25*.07)),outlet=dict(type='outlet',pressure=0.),wall=dict(type='wall')),'rans')
    m=resident_mesh(X,E,groups,dict(boundaries=bcs))
    m.update(initial_velocity=init,inlet_velocity=vel)
    v=vel[inlet,0];load=np.bincount(inlet.ravel(),weights=(area[:,None]/12*(v.sum(axis=1)[:,None]+v)).ravel())
    np.testing.assert_allclose(load.sum()/area.sum(),U,rtol=1e-8)
    audit.update(extra,load=float(np.linalg.norm(load)),bcs=bcs,options=r)
    audit['estimated_yplus']=(np.array(audit['faces']['wall']['centroid_distance_m'])/VIS).tolist()
    np.savez(folder/'mesh.npz',**m)
    write_mesh_vtu(folder/'mesh.vtu',X,E,structured_count=extra.get('structured_tets'))
    if quads is not None:
        steps=r['o_up']+r['o_bend']+r['o_down']
        H=parent_hexes(quads,len(X)//(steps+1),steps)
        write_mesh_vtu(folder/'parent_hex.vtu',X,H,hexahedra=True)
        print(f"O-grid · {len(H):,} parent hexes · 6 tets each · growth from wall {extra['growth_wall_to_core'][0]:.3f} to {extra['growth_wall_to_core'][1]:.3f}",flush=True)
    write(folder/'mesh.json',audit)
    print(f"{len(E):,} tetrahedra, {len(X):,} nodes, minimum quality {audit['min_quality']:.4g}",flush=True)
    if r['method']=='hybrid':
        from .enayet_hybrid import preview_hybrid
        preview_hybrid(folder,X,E,extra['structured_tets'],r)
    else:preview(folder,X,E,m['inlet_faces'],quads)
def preview(folder,X,E,F,quads=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    if quads is not None:
        fig,(parent,ax,bx)=plt.subplots(1,3,figsize=(15,5),width_ratios=(1,1,1.08))
        edges=X[quads[:,[0,1,2,3,0]],1:]
        parent.add_collection(LineCollection(edges,linewidths=.75,colors='#255976'))
        parent.set(xlim=(-.52,.52),ylim=(-.52,.52),aspect='equal')
        parent.set_axis_off()
        parent.set_title('Square core and graded O-grid')
    else:
        fig,(ax,bx)=plt.subplots(1,2,figsize=(11,5),width_ratios=(1,1.3))
    ax.triplot(X[:,1],X[:,2],F,lw=.46,c='#255976');ax.set_title('Inlet after tet split' if quads is not None else 'Inlet cross-section')
    # Intersect actual tetrahedra with the plane of the bend
    z=X[:,2];sel=(z[E].min(1)<=0)&(z[E].max(1)>=0)
    edges=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    lines=[]
    keep=(X[E,0].max(1)>-.5)&(X[E,1].min(1)<3.3)
    for tet in E[sel&keep]:
        v=X[tet];points=list(v[abs(v[:,2])<1e-10,:2])
        for i,j in edges:
            if (v[i,2]>1e-10 and v[j,2]<-1e-10) or (v[j,2]>1e-10 and v[i,2]<-1e-10):
                points.append((v[i,:2]*v[j,2]-v[j,:2]*v[i,2])/(v[j,2]-v[i,2]))
        if len(points)>=3:
            p=np.array(points);d=p-p.mean(0);p=p[np.argsort(np.arctan2(d[:,1],d[:,0]))];lines.append(np.vstack([p,p[0]]))
    bx.add_collection(LineCollection(lines,linewidths=.32,colors='#255976'));bx.set_xlim(-.4,3.4);bx.set_ylim(-.6,3.25)
    t=np.deg2rad(75);p=np.array([2.8*np.sin(t),2.8*(1-np.cos(t))]);s=.5*np.array([-np.sin(t),np.cos(t)])
    bx.plot(*np.stack([p-s,p+s]).T,c='#df5422',lw=2);bx.set_title('Bend midplane and 75° section')
    for axis in [ax,bx]:axis.set_aspect('equal');axis.set_axis_off()
    fig.tight_layout();fig.savefig(folder/'mesh.png',dpi=130);plt.close(fig)
def prepare(folder,s):
    info=read(folder/'mesh.json')
    engine=s.get('engine','perf13')
    if engine=='brp0':s=dict({'fg_cap':36,'br_refresh':2},**s)
    if engine not in ('perf10','perf13','brp0','p2p1'):raise ValueError('Unknown Enayet solver')
    if type(s.get('integrated_budget')) is not bool:
        raise ValueError('Choose Original SST or Integrated production + destruction')
    cfg=configure(dict(turbulence_model='ktau_sst',graddiv=1.,supg=1.,pspg=1.),
        dict(s,mode={'p2p1':'p2p1','brp0':'brp0','perf10':'resident_simple','perf13':'perf13_simple'}[engine],backend='gpu',physics='rans',scheme='steady',wall='bf3',density=1.,nu=NU,checkpoint_every=s['checkpoint'],report=10),
        info['bcs'],folder/'mesh.npz',folder/'solution')
    cfg.update(integrated_budget=s['integrated_budget'],wf_alpha=0.,wall_production='WF0',pg_mode='off',benchmark_spec=dict(id=ID,Re=43000,mesh=info['options']),benchmark_continuity_scale=info['load'])
    if engine=='p2p1':
        from .unified_core import positive
        cfg.update(predictor_shift=positive(s.get('p2_shift',1.2),'P2 predictor shift'))
    if engine=='brp0':cfg.update(integrated_budget=False,wall_production='BR centroid',br_startup_refresh=5)
    if engine=='perf10':
        cfg.update(wall_production='integrated' if s['integrated_budget'] else 'WF0',stabilization_metric='invariant',stabilization_model='bazilevs',wall_quadrature='symmetric_degree6')
    from .enayet_inlet import transfer
    transfer(folder,s,cfg,U)
    write(folder/'model.case',cfg)
    return cfg
if __name__=='__main__':
    mode=sys.argv[1];folder=Path(sys.argv[2]).resolve()
    if mode=='mesh':build(folder,read(folder/'request.json'))
    elif mode=='report':
        from .enayet_report import report
        report(folder)
    else:
        s=read(folder/'settings.json')
        if s.get('engine')=='bf3p0':
            from .enayet_bf3 import run
            if mode not in ('check','solve'):raise ValueError('Unknown solver action')
            run(folder,s,mode=='check')
            sys.exit(0)
        cfg=prepare(folder,s)
        engine=Path(__file__).resolve().parents[1]/'enayet_engine'
        os.environ['PYTHONPATH']=os.pathsep.join([str(engine),str(engine.parent),os.environ.get('PYTHONPATH','')])
        os.chdir(engine.parent if cfg["resident_engine"] in ("brp0","p2p1") else engine)
        cmd=[sys.executable,'-u','-m',cfg['resident_engine']+'.runner',str(folder/'model.case'),'--gpu',str(s['gpu']),'--threads',str(s['threads'])]
        if mode=='check':cmd.append('--check')
        os.execv(sys.executable,cmd)
