# SPDX-License-Identifier: GPL-3.0-or-later
"""Postprocess the actual saved physical solution, not VTU display fields.
Force sign: fluid on exterior boundary, n outward from fluid. SI units.
Weak recovery uses a local face-bubble residual; it is not a unique algebraic
Dirichlet reaction and does not include DCC interior numerical flux terms.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from .unified_core import LOCAL, read, load_npz

PREFIX='integration_face__'
ASSIGN='integration_assignments_json'
VECTOR_FIELDS=('pressure_force_N','resolved_force_N','direct_force_N','reaction_force_N','model_shear_N')

def face_snapshot(raw_X,raw_E,faces,assign,mesh):
    """Match original faces to the numbered prepared mesh, and verify grouping."""
    ids=np.unique(raw_E)
    if not np.array_equal(raw_X[ids],mesh['X']) or not np.array_equal(np.sort(np.searchsorted(ids,raw_E),axis=1),np.sort(mesh['E'],axis=1)):
        raise ValueError('Original face mesh does not match prepared cell numbering')
    if set(faces)!=set(assign):raise ValueError('Original face assignments changed')
    data={PREFIX+k:np.sort(np.searchsorted(ids,f),axis=1).astype(np.int32) for k,f in faces.items()}
    data[ASSIGN]=np.array(json.dumps(assign,sort_keys=True))
    return data

def group_arrays(mesh,cfg):
    return {n:np.asarray(mesh[{'velocity_inlet':'inlet_patch_','pressure_outlet':'outlet_patch_'}.get(b['type'],'patch_')+n],np.int32) for n,b in cfg['boundaries'].items()}

def sorted_rows(a):
    a=np.sort(np.asarray(a),axis=1);return a[np.lexsort(a.T[::-1])]

def validate_original(faces,assign,groups):
    if set(faces)!=set(assign) or set(assign.values())!=set(groups):raise ValueError('Incomplete original surface map')
    for n,f in groups.items():
        g=np.concatenate([faces[k] for k in faces if assign[k]==n]);
        if not np.array_equal(sorted_rows(g),sorted_rows(f)):raise ValueError('Original surfaces do not match solved BC group '+n)

def original_arrays(mesh,cfg,mesh_path):
    groups=group_arrays(mesh,cfg)
    try:
        if ASSIGN in mesh:
            assign=json.loads(str(mesh[ASSIGN].item()));faces={k[len(PREFIX):]:mesh[k] for k in mesh if k.startswith(PREFIX)}
        else:
            # M1 compatibility. Never guess an old individual CAD surface map.
            project=mesh_path.parent;X,E,f=load_npz(project/'raw.npz');assign=read(project/'prepare.json')['assignments'];d=face_snapshot(X,E,f,assign,mesh);faces={k[len(PREFIX):]:v for k,v in d.items() if k.startswith(PREFIX)}
        validate_original(faces,assign,groups)
        return faces,assign,'Original CAD/mesh faces verified against solved groups.'
    except (OSError,KeyError,ValueError,TypeError) as e:
        return groups,{k:k for k in groups},'Original face map unavailable; using verified BC groups only: '+str(e)

def topology(X,E,faces):
    allf=np.sort(E[:,LOCAL].reshape(-1,3),axis=1);order=np.lexsort(allf.T[::-1]);s=allf[order];same=(s[1:]==s[:-1]).all(1)
    if np.any(same[1:]&same[:-1]):raise ValueError('Nonmanifold mesh')
    ex=~(np.r_[False,same]|np.r_[same,False]);F=s[ex];eo=order[ex];lookup={tuple(f):i for i,f in enumerate(F)}
    labels=[];used=np.zeros(len(F),bool)
    for k,f in faces.items():
        try:idx=np.array([lookup[tuple(v)] for v in np.sort(f,axis=1)],np.int64)
        except KeyError as e:raise ValueError('Not an exterior triangle: '+k) from e
        if len(np.unique(idx))!=len(idx) or np.any(used[idx]):raise ValueError('Overlapping integration surfaces')
        used[idx]=True;labels.append((k,idx))
    if not used.all():raise ValueError('Integration surface coverage incomplete')
    owner,opp=np.divmod(eo,4);xyz=X[F];cr=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);mag=np.linalg.norm(cr,axis=1)
    if np.any(mag<=0):raise ValueError('Degenerate surface')
    normal=cr/mag[:,None];normal*=np.where(np.einsum('fi,fi->f',normal,xyz[:,0]-X[E[owner,opp]])>0,1.,-1.)[:,None]
    return F,owner,opp,normal,mag/2,labels

def face_rule(n=4):
    x,w=leggauss(n);x=(x+1)/2;w=w/2
    for a,wa in zip(x,w):
        for b,wb in zip(x,w):yield np.array([a,(1-a)*b,(1-a)*(1-b)]),2*wa*wb*(1-a)

def volume_rule(n=5):
    x,w=leggauss(n);x=(x+1)/2;w=w/2
    for a,wa in zip(x,w):
        for b,wb in zip(x,w):
            for c,wc in zip(x,w):yield np.array([(1-a)*(1-b)*(1-c),a,(1-a)*b,(1-a)*(1-b)*c]),6*wa*wb*wc*(1-a)**2*(1-b)

def dot(a,b):return np.einsum('...i,...i->...',a,b)
def mv(a,b):return np.einsum('...ij,...j->...i',a,b)
def tangent(v,n):return v-dot(v,n)[:,None]*n

def bubble(N,g,ids,hessian=False):
    a,b,c=ids;v=27*N[a]*N[b]*N[c]
    db=27*(N[b]*N[c]*g[:,a]+N[a]*N[c]*g[:,b]+N[a]*N[b]*g[:,c]);H=None
    if hessian:
        H=np.zeros((len(g),3,3))
        for i,j,k in ((a,b,c),(b,c,a),(c,a,b)):
            H+=27*N[i]*(g[:,j,:,None]*g[:,k,None,:]+g[:,k,:,None]*g[:,j,None,:])
    return v,db,H

def wall_shear(uc,n,y,nu):
    ut=tangent(uc,n);speed=np.linalg.norm(ut,axis=1);lo=np.zeros(len(y));hi=np.maximum(speed+np.sqrt(nu*speed/y),1e-9)
    for _ in range(45):
        mid=(lo+hi)/2;up=speed/np.maximum(mid,1e-20);t=.4*up;sp=up+np.exp(-2.2)*(np.exp(np.minimum(t,700))-1-t-t*t/2-t*t*t/6)
        sel=sp>y*mid/nu;lo=np.where(sel,mid,lo);hi=np.where(sel,hi,mid)
    fr=(lo+hi)/2;beta=np.where(speed>1e-10,fr**2/np.maximum(speed,1e-300),nu/y)
    return beta[:,None]*ut

def acceleration(cp,cfg,U):
    if cfg.get('time_scheme','steady')=='steady':return np.zeros_like(U),0.
    dt=float(cp['dt']);old=cp['u_previous'];older=cp['u_older'];order=int(cp['bdf_order'])
    if not np.isfinite(dt) or dt<=0 or order not in (1,2) or old.shape!=U.shape or older.shape!=U.shape:raise ValueError('Missing/invalid BDF checkpoint history')
    return ((U-old)/dt if order==1 else (1.5*(U-old)-.5*(old-older))/dt),1/dt

def integrate(mesh,cp,cfg,faces,assign,chunk=512,direct_groups=None):
    # Live force reports only need the direct stress on selected patches.
    # Keep all impermeable faces in the BF3 reconstruction before filtering.
    quick=direct_groups is not None
    X,E=mesh['X'],mesh['E'];U=np.asarray(cp['u'],float);P=np.asarray(cp['p'],float).reshape(-1);nu=float(cfg['nu']);rho=float(cfg.get('density',1.))
    if not np.array_equal(cp['X'],X) or not np.array_equal(cp['E'],E):raise ValueError('Saved solution and mesh differ: cannot integrate the wrong geometry')
    if U.shape!=X.shape or P.shape!=(len(X),) or not np.isfinite(U).all() or not np.isfinite(P).all() or not math.isfinite(nu+rho) or min(nu,rho)<=0:raise ValueError('Invalid saved fields or fluid properties')
    rans=cfg['flow_model']=='rans';dcc=rans and cfg.get('wall_normal')=='dcc';bf=rans and not dcc and bool(cfg.get('bf3',True));nut=np.asarray(cp['nut'],float) if rans else np.zeros(len(X));
    if nut.shape!=(len(X),) or not np.isfinite(nut).all() or np.any(nu+nut<=0):raise ValueError('Invalid eddy viscosity')
    if rans and cfg.get('wall_sampling')!='centroid':raise ValueError('This report supports validated centroid RANS only, not adaptive wall sampling')
    if dcc:
        V=np.asarray(cp['u_physical_cells'],float)
        if V.shape!=(len(E),4,3) or not np.isfinite(V).all():raise ValueError('DCC checkpoint must contain physical cell velocities')
    else:V=None
    F,owner,opp,norm,area,labels=topology(X,E,faces);nf=len(F)
    model=np.zeros(nf,bool)
    impermeable=np.zeros(nf,bool)
    selected=np.zeros(nf,bool) if quick else np.ones(nf,bool)
    for k,ii in labels:
        typ=cfg['boundaries'][assign[k]]['type']
        model[ii]=typ=='wall_function'
        impermeable[ii]=typ in ('wall_function','slip')
        if quick and assign[k] in direct_groups:selected[ii]=True
    if quick:
        if not selected.any() or not model[selected].all():raise ValueError('Select physical walls for a direct force report')
        labels=[(k,ii) for k,ii in labels if assign[k] in direct_groups]
        yp=np.zeros(nf)
        if np.linalg.norm(np.sum(norm[selected]*area[selected,None],axis=0))>1.e-8*area[selected].sum():
            raise ValueError('Selected force surface is not closed')
    # BF3 correction is defined on every wall of the element, not just the selected surface.
    br=cfg.get('resident_engine')=='brp0'
    p2=cfg.get('resident_engine')=='p2p1'
    if p2:
        from p2p1.fields import Field,curvature
        field=Field(cp)
        coef=field.coefficients()
        beta=np.zeros(nf)
        ywall=np.zeros(nf)
        trace=np.zeros((nf,3))
        beta[model],ywall[model],trace[model]=field.wall_values(F[model])
    elif br:
        from brp0.fields import coefficients,wall_values
        coef=coefficients(cp)
        pcell=cp['p_cell']
        beta=np.zeros(nf)
        ywall=np.zeros(nf)
        beta[model],ywall[model]=wall_values(cp,F[model])
    elif bf:
        coef=np.zeros((len(E),4,3));idx=np.flatnonzero(impermeable);coef[owner[idx],opp[idx]]=(-20/27*dot(U[F[idx]].sum(1),norm[idx]))[:,None]*norm[idx]
    else:coef=None
    if quick:acc,invdt=np.zeros_like(U),0.
    else:acc,invdt=acceleration(cp,cfg,U)
    out={k:np.zeros((nf,3)) for k in VECTOR_FIELDS};pint=rho*(pcell[owner] if br else P[F].mean(1))*area
    gd=float(cfg.get('graddiv',1.));supg=float(cfg.get('supg',1.));metric_mode=cfg.get('stabilization_metric','invariant');rate=cfg.get('stabilization_model','bazilevs')
    legacy=cfg.get('resident_engine')=='perf13' and metric_mode=='legacy'
    if not quick and (not (metric_mode=='invariant' or legacy) or rate!='bazilevs'):
        raise ValueError('Unsupported stabilization metric for weak traction recovery')
    eye=np.eye(3)
    for f in range(4):
        which=np.flatnonzero((opp==f)&selected)
        for start in range(0,len(which),chunk):
            ii=which[start:start+chunk];e=owner[ii];en=E[e];xyz=X[en];J=(xyz[:,1:]-xyz[:,:1]).transpose(0,2,1);det=np.linalg.det(J)
            if np.any(det<=0):raise ValueError('Nonpositive tet in checkpoint')
            vol=det/6;I=np.linalg.inv(J);g=np.concatenate([-I.sum(1)[:,None,:],I],axis=1);n=norm[ii];a=area[ii];v=V[e] if dcc else U[en];p=P[en];nt=nut[en];at=acc[en];C=coef[e] if bf else None
            if br:p=np.broadcast_to(pcell[e,None],(len(e),4))
            gu0=np.einsum('eia,eib->eab',v,g);gp=np.einsum('ei,eia->ea',p,g);gn=np.einsum('ei,eia->ea',nt,g)
            if legacy:
                # Same vertex ordering as PERF13 tet_element.hpp::geometry.
                metric=np.einsum('eia,eib->eab',I,I)
                g2=dot(g[:,0],g[:,0])
            else:
                metric=.75*np.einsum('eia,eib->eab',g,g)
                g2=.25*np.sum(g*g,(1,2))
            m2=np.sum(metric**2,(1,2))
            active=[] if C is None else [q for q in range(4) if np.any(C[:,q])]
            if p2:edge=field.excess(e)
            def fields(N,second=False):
                vel=np.einsum('i,eia->ea',N,v);gu=gu0.copy() if active else gu0;vs=np.zeros_like(vel)
                if p2:
                    dv,dg,vs=curvature(N,g,edge,second)
                    vel+=dv
                    gu=gu+dg
                for q in active:
                    b,db,H=bubble(N,g,LOCAL[q],second);c=C[:,q];vel+=b*c;gu+=c[:,:,None]*db[:,None,:]
                    if second:vs+=np.trace(H,axis1=1,axis2=2)[:,None]*c+mv(H,c)/3
                div=np.trace(gu,axis1=1,axis2=2);S=gu+gu.transpose(0,2,1)-2/3*div[:,None,None]*eye;vis=nu+nt@N
                return vel,gu,div,S,vs,vis
            raw=np.zeros((len(ii),3));reaction=raw.copy()
            for Nf,w in face_rule():
                N=np.zeros(4);N[LOCAL[f]]=Nf;_,_,_,S,_,vis=fields(N);raw+=w*((p@N)[:,None]*n-vis[:,None]*mv(S,n))
            # Weak balance with a cubic bubble, zero trace on the other faces.
            # The normalization integral on the target face is 0.45*area.
            # Uses higher quadrature than production; it is a recovery estimate.
            for N,w in (() if quick else volume_rule()):
                b,db,_=bubble(N,g,LOCAL[f]);vel,gu,div,S,vs,vis=fields(N,True);material=mv(gu,vel)+np.einsum('i,eia->ea',N,at)
                rm=material-vis[:,None]*vs-mv(S,gn)+gp
                den=(cfg['velocity_CI'] if p2 else 36)*vis**2*m2+dot(vel,mv(metric,vel))+4*invdt**2;tm=1/np.sqrt(den);tc=1/(tm*g2)
                R=b*material+vis[:,None]*mv(S,db)-(p@N)[:,None]*db+gd*(tc*div)[:,None]*db+supg*(tm*dot(vel,db))[:,None]*rm
                reaction-=w*vol[:,None]*R/.45
            resolved=rho*a[:,None]*raw;reaction*=rho;direct=resolved.copy();wall=model[ii];shear=np.zeros_like(raw)
            if wall.any():
                uc=fields(np.full(4,.25))[0];y=dot(xyz[:,LOCAL[f][0]]-xyz[:,f],n)/4
                if np.any(y<=0):raise ValueError('Invalid wall distance')
                shear[wall]=rho*a[wall,None]*wall_shear(uc[wall],n[wall],y[wall],nu)
                if quick:
                    yp[ii]=y*np.sqrt(np.linalg.norm(shear,axis=1)/(rho*a))/nu
                if br or p2:
                    wi=ii[wall]
                    shear[wall]=rho*(area[wi]*beta[wi])[:,None]*tangent(trace[wi] if p2 else U[F[wi]].mean(1),norm[wi])
                    if quick:yp[wi]=ywall[wi]
                # For a wall function, use modeled tangential traction, not unresolved viscous shear.
                direct[wall]=dot(resolved[wall],n[wall])[:,None]*n[wall]+shear[wall]
                reaction[wall]=dot(reaction[wall],n[wall])[:,None]*n[wall]+shear[wall]
            out['pressure_force_N'][ii]=pint[ii,None]*n;out['resolved_force_N'][ii]=resolved;out['direct_force_N'][ii]=direct;out['reaction_force_N'][ii]=reaction;out['model_shear_N'][ii]=shear
    def aggregate(name,ii,group):
        aa=float(area[ii].sum());pi=float(pint[ii].sum());d=dict(name=name,group=group,triangles=len(ii),area_m2=aa,pressure_mean_Pa=pi/aa,pressure_integral_Pa_m2=pi)
        for key in VECTOR_FIELDS:
            if quick and key=='reaction_force_N':continue
            d[key]=out[key][ii].sum(0).tolist()
        if quick:
            d['yplus']=float(np.average(yp[ii],weights=area[ii]))
            d['yplus_min']=float(yp[ii].min())
            d['yplus_max']=float(yp[ii].max())
        return d
    rows=[aggregate(k,ii,assign[k]) for k,ii in labels];groups=[aggregate(k,np.concatenate([ii for name,ii in labels if assign[name]==k]),k) for k in cfg['boundaries'] if not quick or k in direct_groups]
    return rows,groups

def combine(rows,method):
    if not rows:raise ValueError('Select at least one surface')
    a=sum(r['area_m2'] for r in rows);p=sum(r['pressure_integral_Pa_m2'] for r in rows);F=np.sum([r[method] for r in rows],axis=0)
    return dict(area_m2=a,pressure_mean_Pa=p/a,pressure_integral_Pa_m2=p,force_N=F.tolist(),mean_traction_Pa=(F/a).tolist())

def report(run):
    run=Path(run).expanduser().resolve();cfg=read(run/'case.json');mp=Path(cfg['mesh']);mp=mp if mp.is_absolute() else run/mp
    with np.load(mp,allow_pickle=False) as f:mesh={k:f[k] for k in f.files}
    with np.load(run/'checkpoint.npz',allow_pickle=False) as f:cp={k:f[k] for k in f.files}
    faces,assign,note=original_arrays(mesh,cfg,mp);rows,groups=integrate(mesh,cp,cfg,faces,assign)
    status=read(run/'result.json') if (run/'result.json').exists() else {};d=dict(version=1,run=str(run),stabilization_metric=cfg.get('stabilization_metric','invariant'),checkpoint_step=int(cp['it']),time_s=float(cp['time']) if 'time' in cp else None,converged=bool(status.get('converged',False)),surface_note=note,sign='Force by fluid on boundary, outward fluid normal; no momentum-flux term.',reaction_note='Local face-bubble weak residual estimate, including SUPG/grad-div and BDF acceleration; not an exact assembled constraint reaction. DCC interior numerical interface terms are excluded. RANS wall tangential force uses centroid Spalding.',pressure_note='Area mean of solved pressure multiplied by density (Pa); pressure integral is scalar Pa m².',faces=rows,groups=groups)
    if cfg.get('resident_engine')=='brp0':
        d.update(pressure_note='P0 trace from the owner tetrahedron, multiplied by density.',
                 reaction_note='Weak recovery estimate with projected eddy viscosity. Direct wall force uses the applied BR wall shear and resolved normal stress.')
    if cfg.get('resident_engine')=='p2p1':
        d.update(pressure_note='Linear pressure integrated on each triangle and multiplied by density.', reaction_note='Weak recovery estimate with P2 velocity, BF3 and projected eddy viscosity. Direct shear uses the P2 face mean and centroid Spalding coefficient.')
    tmp=run/'surface_integrals.tmp';tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(run/'surface_integrals.json')
    with (run/'surface_integrals.csv').open('w',newline='') as f:
        keys=['scope','name','group','triangles','area_m2','pressure_mean_Pa','pressure_integral_Pa_m2']+[key+'_'+ax for key in VECTOR_FIELDS for ax in 'xyz'];writer=csv.DictWriter(f,keys);writer.writeheader()
        for scope,rr in [('face',rows),('group',groups)]:
            for r in rr:
                line={k:v for k,v in r.items() if k not in VECTOR_FIELDS};line['scope']=scope
                for k in VECTOR_FIELDS:line.update({k+'_'+ax:v for ax,v in zip('xyz',r[k])})
                writer.writerow(line)
    print('SURFACE_REPORT',run/'surface_integrals.json',flush=True);return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();report(a.run)
