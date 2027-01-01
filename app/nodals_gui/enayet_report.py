# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample the actual BF3 field on the benchmark diameter, independent of cell ordering."""
import numpy as np
import csv,math,os
from pathlib import Path
from .unified_core import read,write
from .enayet import ID
def reference(name):
    return np.loadtxt(Path(__file__).with_name('enayet_ref')/('enayet_75deg_'+name+'_digitized.csv'),skiprows=1,delimiter=',',usecols=(0,1)).T

def sample(X,E,W,u,q,dof=None,p2=None):
    theta=np.deg2rad(75)
    tang=np.array([np.cos(theta),np.sin(theta),0.])
    inward=np.array([-np.sin(theta),np.cos(theta),0.])
    center=np.array([2.8*np.sin(theta),2.8*(1-np.cos(theta)),0.])
    # Retain tetrahedra intersecting both planes defining the line.
    z=X[:,2];d=(X-center)@tang
    candidates=(z[E].min(1)<1e-8)&(z[E].max(1)>-1e-8)&(d[E].min(1)<1e-8)&(d[E].max(1)>-1e-8)
    T=E[candidates];p=X[T]
    inv=np.linalg.inv(p[:,1:]-p[:,:1])
    a=np.einsum('ei,eij->ej',center-.5*inward-p[:,0],inv)
    b=np.einsum('i,eij->ej',inward,inv)
    a=np.column_stack([1-a.sum(1),a]);b=np.column_stack([-b.sum(1),b])
    if p2 is not None:
        coef=p2.coefficients()
        ids=np.flatnonzero(candidates)
    elif dof is None:W=set(map(tuple,np.sort(W,axis=1)))
    else:bubbles=dof[candidates,4:]
    vel=np.full((len(q),3),np.nan)
    for j,row in enumerate(T):
        N=a[j]+q[:,None]*b[j]
        i=np.flatnonzero((N.min(1)>=-1.e-7)&np.isnan(vel[:,0]))
        if not len(i):continue
        if p2 is not None:
            vel[i]=p2.at(ids[j],N[i],coef)
            continue
        v=N[i]@u[row]
        if dof is not None:
            # Native P1+BF3 has a vector coefficient on EVERY face, including
            # interior faces. hxt2::tet_basis uses 27 times the face product.
            basis=27*np.column_stack([N[i][:,np.arange(4)!=a].prod(1) for a in range(4)])
            vel[i]=v+basis@u[bubbles[j]]
            continue
        for omit in range(4):
            f=np.delete(np.arange(4),omit)
            if tuple(sorted(row[f])) not in W:continue
            p0,p1,third=X[row[f]]
            n=np.cross(p1-p0,third-p0);n/=np.linalg.norm(n)
            v-=20*np.prod(N[i][:,f],1)[:,None]*(u[row[f]].sum(0)@n)*n
        vel[i]=v
    return np.linalg.norm(vel,axis=1),vel@tang

def report(folder):
    cfg=read(folder/'case.json')
    if cfg.get('benchmark_spec',{}).get('id')!=ID:raise ValueError('Select an Enayet run folder with a completed checkpoint.')
    path=Path(cfg.get('mesh','mesh.npz'))
    if not path.exists():path=folder.parent/'mesh.npz'
    x,exp=reference('experimental')[:,1:-1];xf,fl=reference('commercial')
    q=np.unique(np.r_[np.linspace(0,1,501),x])
    coupled=cfg.get('resident_engine')=='bf3p0'
    if coupled:
        from .enayet_bf3 import fields
        X,E,dof,u,it,yp=fields(folder,cfg)
        speed,axial=sample(X,E,None,u,q,dof)
    else:
        with np.load(path) as m,np.load(folder/'checkpoint.npz') as ck:
            X,E,W=m['X'],m['E'],m['wall_faces']
            if not np.array_equal(ck['E'],E) or not np.allclose(ck['X'],X,atol=1e-6):raise ValueError('Mesh differs from saved fields')
            br=cfg.get('resident_engine')=='brp0'
            p2=cfg.get('resident_engine')=='p2p1'
            if p2:
                from p2p1.fields import Field
                field=Field(ck)
                speed,axial=sample(X,E,None,None,q,p2=field)
            elif br:
                from brp0.fields import vectors,wall_values
                F,v=vectors(ck)
                dof=np.column_stack((E,len(X)+F))
                speed,axial=sample(X,E,None,np.vstack((ck['u'],v)),q,dof)
            else:speed,axial=sample(X,E,W,ck['u'].astype(float),q)
            it=int(ck['it']);a,b,c=X[W].transpose(1,0,2)
            yp=float(np.average(field.wall_values(W)[1] if p2 else wall_values(ck,W)[1] if br else ck['wall_states'][:,6],weights=np.linalg.norm(np.cross(b-a,c-a),axis=1)))
    vals=speed[np.searchsorted(q,x)];flv=np.interp(x,xf,fl)
    if not np.isfinite(vals).all():raise ValueError('Some interior markers fall outside the meshed section. Refine the wall surface.')
    status='INTERIM'
    if (folder/'result.json').exists():
        result=read(folder/'result.json')
        if not coupled and result['steps']==it:status='PASS' if result['converged'] and result.get('residual_audit_ok',False) else 'UNCONVERGED'
        if coupled:
            if result['exit_code']:status='FAILED'
            elif result['steps']==it:status='CONVERGED' if result['converged'] else 'UNCONVERGED'
    rms=lambda y:float(np.mean(y**2)**.5)
    model='Integrated P and D' if cfg.get('integrated_budget') else 'Original SST'
    mesh=cfg['benchmark_spec']['mesh']['method']
    mesh_label='O-grid' if mesh=='ogrid' else mesh
    if mesh=='hybrid':
        options=cfg['benchmark_spec']['mesh']
        mesh_label=('Hybrid ring' if options['keep_box'] else 'Hybrid bend')+f" +{.15*options.get('downstream_pct',0):g}D h={options['bend_h']:g}"
    engine=cfg.get('resident_engine','perf13').upper()
    metric=cfg.get('stabilization_metric','legacy')
    if coupled:
        engine='P1+BF3/P0'
        metric='FGMRES'
        model='k–ω SST'
    if cfg.get('resident_engine')=='brp0':
        engine='BR/P0'
        metric='FGMRES + Vanka + AMG'
        model='k–τ SST'
    if cfg.get('resident_engine')=='p2p1':
        engine='P2/P1'
        metric='Invariant VMS • SIMPLE'
        model='k–τ SST'
    inlet=cfg.get('mapped_inlet',{}).get('meta',{}).get('label','1/7 power law')
    info=dict(reference_source='Commercial code public data',inlet=inlet,engine=engine,metric=metric,step=it,status=status,model=model,method=mesh,tets=len(E),yplus=yp,rmse_exp=rms(vals-exp),rmse_commercial=rms(vals-flv),commercial_exp=rms(flv-exp),dip_speed=float(vals[6]),recovery=float(vals[9]-vals[6]))
    if mesh=='hybrid':info.update({k:options[k] for k in ('keep_box','bend_h','join_h','blend','radial_blend')})
    if mesh=='hybrid':
        info.update(downstream_pct=options.get('downstream_pct',0),downstream_D=.15*options.get('downstream_pct',0))
    if coupled:info.update(sampling=cfg['sampling'],supg=False,yplus_source='lagged F2')
    for file,head,rows in [('markers75','distance_D,Enayet,Commercial code public data,NodalS',zip(x,exp,flv,vals)),('profile75','distance_D,Commercial code public data,NodalS,streamwise',zip(q,np.interp(q,xf,fl),speed,axial)),('summary75',','.join(info),[list(info.values())])]:
        with open(folder/(file+'.tmp'),'w') as f:
            f.write(head+'\n');csv.writer(f).writerows(rows)
        os.replace(folder/(file+'.tmp'),folder/(file+'.csv'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10.7,6.3));fig.subplots_adjust(left=.095,bottom=.15,right=.97,top=.82)
    fig.text(.095,.918,'Enayet 90° bend   /   Velocity magnitude at 75°',weight='bold',size=17)
    fig.text(.095,.861,f'{engine} {metric}  •  {status}  •  Step {it}  •  {model}  •  {mesh_label}  •  {len(E):,} tets  •  y⁺ {yp:.2f}',size=9)
    fig.text(.97,.922,'Inlet · '+inlet,ha='right',size=8)
    if coupled:
        fig.text(.095,.828,cfg['sampling']+'   •   SUPG off   •   y⁺ from previous F2 wall fit',size=9)
    ax.plot(x,exp,'o',color='#142a3b',label='Enayet experiment',zorder=3)
    ax.plot(xf,fl,'--',lw=2,c='#5269a4',label='Commercial code public data')
    ax.plot(q,speed,lw=2.5,c='#c84915',label='NodalS P1+BF3/P0' if coupled else 'NodalS')
    ax.axvspan(x[6],x[9],color='#dfeceb',alpha=.6,zorder=0)
    ax.set(xlim=(0,1),ylim=(0,max(1.23,np.nanmax(speed)*1.06)),xlabel='Distance from outer wall / D',ylabel='Speed (m/s)')
    ax.grid(color='#e4e9ef');ax.set_axisbelow(True);ax.legend(loc='lower left')
    ax.text(.98,.045,'RMSE vs experiment %.5f m/s\nRMSE vs Commercial code public data %.5f m/s'%(info['rmse_exp'],info['rmse_commercial']),transform=ax.transAxes,ha='right',size=11)
    fig.text(.095,.024,'12 interior Enayet markers     •     Shading marks the measured recovery interval     •     No extrapolation outside the mesh',size=9)
    fig.savefig(folder/'Enayet75.tmp.png',dpi=145);plt.close(fig)
    os.replace(folder/'Enayet75.tmp.png',folder/'Enayet75.png')
    write(folder/'summary75.json',info);print(info)
    return info
