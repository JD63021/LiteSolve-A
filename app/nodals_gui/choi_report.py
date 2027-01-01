# SPDX-License-Identifier: GPL-3.0-or-later
"""Five aligned Choi centre-plane profiles and independent Azore comparison."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .unified_core import read, write
from .unified_choi import ANGLES, DATA, D, RC, UB, PROFILE, validate, inlet


def references():
    exp,az=[np.loadtxt(DATA/name,delimiter=',',skiprows=1) for name in ('choi.csv','azore.csv')]
    if not np.isfinite(exp).all() or not np.isfinite(az).all():
        raise ValueError('Invalid reference data')
    for a in ANGLES:
        m=exp[exp[:,0]==a,1:]
        z=az[az[:,0]==a,1:]
        if len(m)!=14 or len(z)<2 or any(np.any(np.diff(x[:,0])<=0) for x in (m,z)):
            raise ValueError('Missing or unordered reference points')
        yield a,m,z


def profile(X,E,u,angle,dist,cells=None,p2=None):
    """Sample inner to outer in mm. Reject the opposite straight at 0 and 180°."""
    theta=np.deg2rad(angle)
    sn,cs=np.sin(theta),np.cos(theta)
    tangent=np.array([cs,-sn,0.])
    r=X[:,0]*sn+(X[:,1]+RC)*cs
    s=X[:,0]*cs-(X[:,1]+RC)*sn
    mask=(abs(s)<1e-8*D)&(r>RC-D)&(abs(X[:,2])<1e-8*D)
    ids=np.flatnonzero(mask)
    ids=ids[np.argsort(r[ids])]
    abscissa=(r[ids]-RC+D/2)*1000
    if (len(ids)<3 or abs(abscissa[0])>1e-6 or abs(abscissa[-1]-D*1000)>1e-6
            or np.any(np.diff(abscissa)<=0) or min(dist)<-1e-7 or max(dist)>1000*D+1e-7):
        raise ValueError(f'Missing aligned Choi traverse at {angle}°')
    # Probe lines are actual chains of edges. The cubic BF3 bubbles are zero
    # on every edge. For DCC average the incident, discontinuous affine traces.
    active=np.flatnonzero(mask[E].sum(1)>=2)
    ab=np.sort(E[active][mask[E[active]]].reshape(-1,2),axis=1)
    edges=np.sort(np.c_[ids[:-1],ids[1:]],axis=1)
    if not np.array_equal(np.unique(ab,axis=0),np.unique(edges,axis=0)):
        raise ValueError(f'Nonconforming Choi traverse at {angle}°')
    if p2 is not None:
        seg=np.clip(np.searchsorted(abscissa,dist,side='right')-1,0,len(edges)-1)
        t=(dist-abscissa[seg])/(abscissa[seg+1]-abscissa[seg])
        m=p2.edge_values(edges)@tangent
        z=u[ids]@tangent
        return (1-t)*(1-2*t)*z[seg]+t*(2*t-1)*z[seg+1]+4*t*(1-t)*m[seg]
    if cells is None:return np.interp(dist,abscissa,u[ids]@tangent)
    values=np.empty(len(dist))
    seg=np.clip(np.searchsorted(abscissa,dist,side='right')-1,0,len(edges)-1)
    for i,pair in enumerate(edges):
        take=seg==i
        if not take.any():continue
        owners=active[(ab==pair).all(1)]
        a,b=[cells[owners][E[owners]==j].mean(0)@tangent for j in ids[i:i+2]]
        values[take]=a+(b-a)*(dist[take]-abscissa[i])/(abscissa[i+1]-abscissa[i])
    # At an exact vertex include all incident traces, including cells touching
    # only that vertex, as in the original Choi postprocessor.
    for i,id_ in enumerate(ids):
        take=abs(dist-abscissa[i])<1e-8
        if take.any():values[take]=cells[E==id_].mean(0)@tangent
    return values


def pressures(mesh,X,u,p,rho,p2=None):
    result=[]
    phi=np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    w=np.array([-27.,25.,25.,25.])/48
    if p2 is not None:
        from .unified_surface import face_rule
        pts=list(face_rule(4))
        phi,w=map(np.asarray,zip(*pts))
    for key,direction in [('inlet_faces',1.),('outlet_faces',-1.)]:
        f=mesh[key]
        a,b,c=X[f].transpose(1,0,2)
        area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
        v=phi@u[f]
        if p2 is not None:
            edges=np.array([[0,1],[1,2],[2,0]])
            v=(phi*(2*phi-1))@u[f]+(4*phi[:,edges].prod(2))@p2.edge_values(f[:,edges])
        flux=area[:,None]*w*direction*v[:,:,0]
        pt=p[f]@phi.T+.5*np.sum(v*v,axis=2)
        result.append((np.average(p[f].mean(1),weights=area),flux.sum(),
                       (flux*pt).sum()/flux.sum() if flux.sum()>0 else None))
    a,b=result
    return dict(dp_Pa=float(rho*(a[0]-b[0])),outlet_flux_error_pct=float(100*(b[1]/a[1]-1)),
                total_dp_Pa=float(rho*(a[2]-b[2])) if a[2] is not None and b[2] is not None else None)


def compute(mesh,cp,cfg,result):
    bc=validate(cfg,mesh,cfg.get('benchmark_spec'))
    if bc.get('profile')!=PROFILE:raise ValueError('Expected the developed square inlet')
    X,E=mesh['X'],mesh['E']
    if not np.array_equal(cp['X'],X) or not np.array_equal(cp['E'],E):
        raise ValueError('Saved solution and prepared mesh differ')
    u=np.asarray(cp['u'],float)
    if u.shape!=X.shape or not np.isfinite(u).all():raise ValueError('Invalid checkpoint velocity')
    ids,v,area=inlet(mesh,bc['speed_m_s'])
    if not np.allclose(u[ids],v,rtol=2e-5,atol=2e-6*bc['speed_m_s']):
        raise ValueError('Saved inlet differs from the developed Choi trace')
    mean=np.average(u[mesh['inlet_faces'],0].mean(1),weights=area)
    re=mean*D/cfg['nu']
    cells=p2=None
    if cfg.get('resident_engine')=='p2p1':
        from p2p1.fields import Field
        p2=Field(cp)
    if cfg.get('wall_normal')=='dcc':
        cells=np.asarray(cp['u_physical_cells'],float)
        if cells.shape!=(len(E),4,3) or not np.isfinite(cells).all():raise ValueError('Invalid DCC field')
    step=int(cp['it'])
    if result.get('steps',step)!=step:result={}
    warnings=[]
    if not result.get('converged'):warnings.append('Diagnostic comparison. Convergence unconfirmed.')
    if abs(re/72600-1)>.005 or abs(mean/UB-1)>.005:
        warnings.append('Flow differs from the nominal experiment. Reference velocities are unchanged.')
    curves=[];matched=[];scores=[]
    def score(label,x):
        e=x[:,3]-x[:,2]
        mask=np.isfinite(x[:,4])
        def rms(v):return float(np.sqrt(np.mean(v**2)))
        return dict(angle_deg=label,n=len(x),rmse_m_s=rms(e),rmse_pct_Uref=100*rms(e)/UB,
                    bias_m_s=float(e.mean()),azore_n=int(mask.sum()),
                    azore_vs_choi_m_s=rms(x[mask,4]-x[mask,2]),
                    lite_vs_azore_m_s=rms(x[mask,3]-x[mask,4]),
                    lite_vs_choi_common_m_s=rms(e[mask]))
    for angle,obs,az in references():
        line=np.linspace(.5,D*1000-.5,177)
        pred=profile(X,E,u,angle,np.r_[line,obs[:,0]],cells,p2)
        curves.extend([angle,x,y] for x,y in zip(line,pred))
        vals=np.interp(obs[:,0],az[:,0],az[:,1],left=np.nan,right=np.nan)
        rows=np.c_[np.full(len(obs),angle),obs,pred[len(line):],vals]
        scores.append(score(angle,rows))
        matched.extend(rows)
    scores.append(score('All',np.asarray(matched)))
    data=dict(benchmark=cfg['benchmark_spec'],checkpoint_step=step,converged=bool(result.get('converged')),
              reported_centroid_yplus=result.get('yp'),Re=float(re),bulk_m_s=float(mean),
              field='Physical DCC' if cells is not None else 'P1 + BF3 on mesh edges',
              warnings=warnings,scores=scores,reference_speed_m_s=UB,
              references='Approximate Choi et al. measurements and Azore CFD curves digitized from Azore Figs. 4–8. No extrapolation.')
    if cfg.get('resident_engine')=='brp0':
        from brp0.fields import cap_pressures
        data['field']='BR/P0 on mesh edges'
        data.update(cap_pressures(mesh,cp,cfg['density']))
    elif 'p' in cp:
        p=np.asarray(cp['p'],float).reshape(-1)
        if len(p)!=len(X) or not np.isfinite(p).all():raise ValueError('Invalid checkpoint pressure')
        if p2 is not None:data['field']='P2 on mesh edges'
        data.update(pressures(mesh,X,u,p,cfg['density'],p2))
    return data,curves,matched


def draw(dest,data,curves):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    ink,blue,green,orange='#18374c','#0068b8','#008274','#cb4b10'
    fig=Figure(figsize=(15,6.9),facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.066,.928,'Choi U-bend    /    Streamwise velocity',size=20,weight='bold',color=ink)
    status='Converged' if data['converged'] else ('Interim' if data.get('final_checkpoint') is False else 'Diagnostic')
    fig.text(.965,.935,f"Re {data['Re']:,.0f}    •    Iteration {data['checkpoint_step']:,}    •    {status}",
             ha='right',size=12,color=ink)
    axes=fig.subplots(1,5,sharey=True,sharex=True)
    fig.subplots_adjust(left=.067,right=.966,top=.776,bottom=.267,wspace=.14)
    paths=np.asarray(curves)
    for i,(angle,obs,az) in enumerate(references()):
        ax=axes[i]
        a=paths[paths[:,0]==angle]
        ax.plot(a[:,2],a[:,1],color=blue,lw=2.5,label='LiteSolve-A')
        ax.plot(az[:,1],az[:,0],color=green,lw=2,ls='--',label='Azore CFD')
        ax.scatter(obs[:,1],obs[:,0],s=33,edgecolor=orange,facecolor='white',lw=1.35,zorder=4,label='Choi measurements')
        ax.set_title(f'{angle}°',color=ink,weight='bold',size=14,pad=9)
        ax.set_ylim(0,D*1000)
        ax.set_yticks([0,20,40,60,80,88.9])
        ax.grid(True,color='#dae5eb',lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink,labelsize=10)
        ax.locator_params(axis='x',nbins=5)
        for side in ('top','right'):ax.spines[side].set_visible(False)
        for side in ('left','bottom'):ax.spines[side].set_color('#8ca6b4')
        score=data['scores'][i]
        ax.text(.5,-.155,f"{score['rmse_m_s']:.3f} m/s",ha='center',transform=ax.transAxes,weight='bold',color=ink,size=12)
    axes[0].set_ylabel('Distance from inner wall (mm)',color=ink,labelpad=10,size=12)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.864),ncol=3,frameon=False,fontsize=12)
    fig.text(.067,.113,'Horizontal axis    Streamwise velocity (m/s)      •      Below each panel    LiteSolve-A RMSE against 14 Choi markers',size=12,color=ink)
    fig.text(.067,.053,data['references'],color='#506979',size=10.5)
    fig.savefig(dest/'profiles.png',dpi=145)


def write_report(dest,data,curves,matched):
    dest.mkdir(parents=True,exist_ok=True)
    draw(dest,data,curves)
    for name,head,rows in [
        ('profiles',['angle_deg','inner_distance_mm','LiteSolve_m_s'],curves),
        ('matched',['angle_deg','inner_distance_mm','Choi_m_s','LiteSolve_m_s','Azore_m_s'],matched),
        ('rmse',list(data['scores'][0]),[s.values() for s in data['scores']])]:
        with (dest/(name+'.csv')).open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(head)
            for row in rows:writer.writerow(['' if isinstance(v,float) and not np.isfinite(v) else v for v in row])
    write(dest/'summary.json',data)


def report(run):
    run=Path(run).expanduser().resolve()
    cfg=read(run/'case.json')
    result=read(run/'result.json') if (run/'result.json').is_file() else {}
    with np.load(run/cfg['mesh'],allow_pickle=False) as mesh,np.load(run/'checkpoint.npz',allow_pickle=False) as cp:
        output=compute(mesh,cp,cfg,result)
    data=output[0]
    dest=run/'choi_reports'/f"it_{data['checkpoint_step']:06d}"
    write_report(dest,*output)
    tmp=run/'choi_report.tmp.json'
    write(tmp,dict(directory=str(dest.relative_to(run))))
    tmp.replace(run/'choi_report.json')
    print('CHOI_REPORT',dest,flush=True)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    report(parser.parse_args().run)
