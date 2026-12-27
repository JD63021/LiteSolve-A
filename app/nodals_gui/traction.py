"""Read-only integration on exact saved checkpoints (SI, fluid on exterior).
Direct P1 stress uses rho[p I - (nu+nut)(grad U+grad U^T-2/3 div U I)] n.
The pressure is the solver's pressure variable (no separate isotropic k term).
BF3 reaction is recovered using the original solver-side FP64 diagnostic, when available.
"""
from pathlib import Path
import numpy as np
from . import core


def checkpoints(run):
    if not run:return []
    run=Path(run);by_it={}
    for path in sorted((run/'checkpoints').glob('it_*.npz'))+[run/'checkpoint.npz']:
        try:
            with np.load(path,allow_pickle=False) as d:
                if not {'it','X','E','u','p'}<=set(d.files):continue
                it=int(d['it']);by_it[it]=path
        except (OSError,ValueError,KeyError,EOFError):continue
    return sorted(by_it.items(),reverse=True)


def patch_key(name,bc):
    return ('inlet_patch_' if bc['type']=='velocity_inlet' else 'outlet_patch_' if bc['type']=='pressure_outlet' else 'patch_')+name


def owner_index(E,F):
    """Find the unique owner of each exterior triangle, irrespective of face orientation."""
    local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    def key(a):return np.ascontiguousarray(np.sort(a,axis=1),dtype=np.int64).view(np.dtype([('a','i8'),('b','i8'),('c','i8')])).ravel()
    full=key(E[:,local].reshape(-1,3));order=np.argsort(full);sortedkey=full[order];q=key(F)
    lo=np.searchsorted(sortedkey,q,'left');hi=np.searchsorted(sortedkey,q,'right')
    if np.any(hi-lo!=1):raise ValueError('Selection contains non-exterior or unmatched triangles')
    if len(np.unique(q))!=len(q):raise ValueError('Duplicate selected faces')
    return order[lo]//4


def direct(X,E,U,P,nut,F,rho,nu):
    owner=owner_index(E,F);tet=E[owner];xf=X[F]
    cr=np.cross(xf[:,1]-xf[:,0],xf[:,2]-xf[:,0]);area=np.linalg.norm(cr,axis=1)/2
    if np.any(area<=0):raise ValueError('Degenerate face')
    normal=cr/(2*area[:,None]);normal*=np.sign(np.einsum('ij,ij->i',normal,xf.mean(1)-X[tet].mean(1)))[:,None]
    inv=np.linalg.inv((X[tet[:,1:]]-X[tet[:,:1]]).transpose(0,2,1));grad=np.concatenate((-inv.sum(1)[:,None,:],inv),axis=1)
    gu=np.einsum('eia,eib->eab',U[tet],grad);strain=gu+gu.transpose(0,2,1)-2/3*np.trace(gu,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    press=P[F].mean(1)[:,None]*normal
    visc=-(nu+nut[F].mean(1))[:,None]*np.einsum('eab,eb->ea',strain,normal)
    integ=lambda v:rho*np.sum(area[:,None]*v,axis=0)
    tr=press+visc;nd=np.einsum('ea,ea->e',tr,normal)[:,None]*normal
    return dict(area_m2=float(area.sum()),pressure_N=integ(press),viscous_N=integ(visc),direct_P1_N=integ(tr),direct_normal_N=integ(nd)),area


def bf3_wall_recovery(root, cfg, X,E,U,P,nut,W,F,states):
    """Use the existing pure NumPy a5_reaction algorithm for a subset of walls.
    All wall faces on an owner cell participate in its BF3 reconstruction.
    Only the selected wall triangles are integrated; no GPU solve is performed.
    """
    import importlib.util
    module=Path(root)/('wall_sst' if cfg.get('backend')=='gpu' else 'generalized_cpu')/'a5_reaction.py'
    if not module.is_file():raise ValueError('Original a5_reaction.py unavailable')
    spec=importlib.util.spec_from_file_location('_nodals_a5_checkpoint_recovery',module)
    a5=importlib.util.module_from_spec(spec);spec.loader.exec_module(a5)
    owners,inv,opp,mask=a5.topology(E,W)
    ix={tuple(f):i for i,f in enumerate(np.sort(W,axis=1))};selected=np.array([ix[tuple(f)] for f in np.sort(F,axis=1)])
    ids=np.unique(inv[selected]);out={k:np.zeros(3) for k in ('normal_reaction','normal_direct','stabilization','model_shear')}
    for start in range(0,len(ids),256):
        part=ids[start:start+256];e=E[owners[part]]
        d=a5.evaluate(X[e],U[e],P[e],nut[e],mask[part],cfg['nu'],cfg['graddiv'],cfg['supg'])
        s=selected[np.isin(inv[selected],part)];j=np.searchsorted(part,inv[s]);f=opp[s]
        area=d['area'][j,f];n=d['normal'][j,f]
        for k,key in (('normal_reaction','reaction'),('normal_direct','direct'),('stabilization','stabilization')):
            out[k]+=np.sum(area[:,None]*n*d[key][j,f,None],axis=0)
        out['model_shear']+=np.sum(area[:,None]*states[s,5,None]*states[s,:3],axis=0)
    out={k:float(cfg['density'])*v for k,v in out.items()}
    return dict(BF3_recovered_normal_reaction_N=out['normal_reaction'],BF3_recovered_normal_direct_N=out['normal_direct'],BF3_recovered_stabilization_N=out['stabilization'],BF3_reaction_plus_saved_shear_N=out['normal_reaction']+out['model_shear'],BF3_direct_plus_saved_shear_N=out['normal_direct']+out['model_shear'])


def read_force(run,checkpoint,name,face_id=None,solver_root=None):
    run=Path(run);cfg=core.read_json(run/'case.json');rho=float(cfg['density']);nu=float(cfg['nu'])
    with np.load(core.resolve(run,cfg['mesh']),allow_pickle=False) as mesh, np.load(checkpoint,allow_pickle=False) as cp:
        X,E=cp['X'],cp['E'];U,P=cp['u'],cp['p'].ravel();it=int(cp['it']);nut=cp['nut'].ravel() if 'nut' in cp else np.zeros(len(X))
        if not np.array_equal(X,mesh['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(mesh['E'],axis=1)):raise ValueError('Checkpoint and original mesh differ; refusing force integration.')
        if U.shape!=X.shape or P.shape!=(len(X),) or nut.shape!=(len(X),) or not all(np.isfinite(a).all() for a in (U,P,nut)):raise ValueError('Invalid checkpoint fields')
        bc=cfg['boundaries'][name];F=mesh[patch_key(name,bc)]
        if face_id is not None:
            # Geometry-first mesh adapter compacts unused nodes via sorted unique IDs.
            # Verify node identity before using the CAD triangle grouping.
            geom=Path(cfg['mesh']).resolve().parent.parent/'geometry.npz'
            with np.load(geom,allow_pickle=False) as g:
                ids=np.unique(g['E']);original=g['X'][ids]
                if not np.array_equal(original,X):raise ValueError('CAD mesh node order differs from checkpoint')
                raw=g['face_'+str(face_id)];F=np.searchsorted(ids,raw)
                if np.any(F>=len(ids)) or not np.array_equal(ids[F],raw):raise ValueError('CAD face has unmatched nodes')
                if not {tuple(f) for f in np.sort(F,axis=1)}<={tuple(f) for f in np.sort(mesh[patch_key(name,bc)],axis=1)}:raise ValueError('CAD face not contained in selected boundary patch')
        out,area=direct(X,E,U,P,nut,F,rho,nu)
        if cfg.get('bf3',False):out.update(direct_bf3(X,E,U,P,nut,F,mesh['wall_faces'],rho,nu))
        if bc['type'] in ('wall_function','slip') and 'adaptive_wall_states' in cp:
            W=mesh['wall_faces'];states=cp['adaptive_wall_states']
            if states.shape!=(len(W),8) or not np.isfinite(states).all():raise ValueError('Invalid saved wall-state layout')
            ix={tuple(f):i for i,f in enumerate(np.sort(W,axis=1))};s=states[[ix[tuple(f)] for f in np.sort(F,axis=1)]]
            shear=rho*np.sum(area[:,None]*s[:,5,None]*s[:,:3],axis=0)
            out['applied_wall_model_shear_N']=shear
            out['P1_normal_plus_model_shear_N']=out['direct_normal_N']+shear
            if 'direct_BF3_normal_N' in out:out['BF3_normal_plus_model_shear_N']=out['direct_BF3_normal_N']+shear
            if solver_root:
                try:out.update(bf3_wall_recovery(solver_root,cfg,X,E,U,P,nut,W,F,states))
                except (OSError,ValueError,ImportError,KeyError,AttributeError,RuntimeError) as exc:out['recovery_note']=str(exc)
        # A recorded BF3 normal reaction is not equivalent to a reconstructed P1 stress.
        # Only use the report at exactly the selected iteration, and whole named patch.
        if face_id is None:
            for row in reversed(core.history(run)):
                if row.get('it')==it:
                    rec=row.get('wall_patches',{}).get(name,{})
                    for k in ('normal_reaction_N','normal_direct_N','applied_shear_N','reaction_plus_shear_N','direct_plus_shear_N','stabilization_N'):
                        if k in rec:out['solver_'+k]=np.asarray(rec[k],float)
                    break
        out['it']=it;out['name']=name;out['type']=bc['type'];out['face_id']=face_id
        return out


def report(d):
    lines=[f"Iteration {d['it']} | {d['name']} ({d['type']})"+(f" | CAD surface {d['face_id']}" if d['face_id'] is not None else ''),
           f"Selected area: {d['area_m2']:.9g} m²",'Integrated force [N] — fluid acting outward on boundary',f"{'Contribution':41s} {'Fx':>14s} {'Fy':>14s} {'Fz':>14s}"]
    for k,v in d.items():
        if k.endswith('_N'):
            lines.append(f'{k:41s} '+ ' '.join(f'{x:14.7e}' for x in v))
    lines+=['','Direct P1 = pressure + effective deviatoric viscous stress; not the full BF3 reconstructed stress.',
            'Direct BF3 = enriched velocity-gradient stress at surface quadrature; distinct from wall reaction.',
            'Wall-model shear uses saved states. Prefer solver_reaction_plus_shear_N or BF3_reaction_plus_saved_shear_N on walls.',
            'Inlet/outlet forces are stress integrals, not momentum flux or solid-body drag.',
            'For flow in +Z, Fz is the axial component; Fx and Fy are transverse.']
    if d.get('recovery_note'):lines.append('BF3 recovery unavailable: '+d['recovery_note'])
    if d['type']=='wall_function' and not any(k in d for k in ('solver_reaction_plus_shear_N','BF3_reaction_plus_saved_shear_N')):lines.append('No exact solver reaction report/recovery for this patch/checkpoint; no reaction value has been fabricated.')
    return '\n'.join(lines)


def pipe_report(run, checkpoint):
    cfg=core.read_json(Path(run)/'case.json')
    with np.load(cfg['mesh'],allow_pickle=False) as m, np.load(checkpoint,allow_pickle=False) as cp:
        if 'section_nodes' not in m or cfg.get('flow_model')=='laminar' or not cfg.get('pipe50_diagnostics',False):return ''
        if not np.array_equal(m['X'],cp['X']) or not np.array_equal(np.sort(m['E'],axis=1),np.sort(cp['E'],axis=1)):raise ValueError('Pipe mesh mismatch')
        ids,tri,a,s,axis,D=(m[k] for k in ('section_nodes','section_tri','section_area','section_s','axis','diameter'));rho=float(cfg['density']);p=rho*cp['p'].ravel();u=cp['u']@axis
        P=(p[ids][:,tri].mean(2)*a).sum(1)/a.sum();Ub=float((u[ids[0]][tri].mean(1)*a).sum()/a.sum());Re=abs(Ub)*float(D)/float(cfg['nu'])
        if Re<=0:return 'Pipe check unavailable: zero inlet velocity.'
        f=.03
        for _ in range(50):f=1/(-2*np.log10(2.51/(Re*np.sqrt(f))))**2
        ref=f*(s[-1]/float(D)/4)*rho*Ub**2/2;dp=-np.diff(np.interp(np.linspace(s[0],s[-1],5),s,P))
        lines=[f'Pipe Moody check: Re={Re:.5g}, f={f:.7g}, reference ΔP per quarter={ref:.7g} Pa']
        for j,v in enumerate(dp):lines.append(f'{j*12.5:4.1f}–{(j+1)*12.5:4.1f}D : ΔP={v:.8g} Pa  error={100*(v/ref-1):+.4f}%')
        lines.append(f'Whole pipe ΔP={dp.sum():.8g} Pa  error={100*(dp.sum()/(4*ref)-1):+.4f}%')
        if 'adaptive_wall_states' in cp:
            W=m['wall_faces'];state=cp['adaptive_wall_states'];X=m['X'];v=X[W]
            if state.shape==(len(W),8):
                area=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)/2
                shear=state[:,5]*(state[:,:3]@axis);z=v.mean(1)@axis;quarter=np.clip(np.floor(4*(z-s[0])/(s[-1]-s[0])).astype(int),0,3)
                fq=8*np.bincount(quarter,weights=area*shear,minlength=4)/np.bincount(quarter,weights=area,minlength=4)/Ub**2
                lines.append('Quarter wall Moody errors [%]: '+', '.join(f'{100*(q/f-1):+.4f}' for q in fq))
                fw=8*np.dot(area,shear)/area.sum()/Ub**2;lines.append(f'Whole wall friction error={100*(fw/f-1):+.4f}%')
        return '\n'.join(lines)


def direct_bf3(X,E,U,P,nut,F,W,rho,nu):
    """Direct stress with BF3 enrichment on each selected exterior face.
    Face Duffy Gauss quadrature integrates linear viscosity times quadratic
    reconstructed velocity gradient; this is not a residual-based reaction.
    """
    local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    owner=owner_index(E,F)
    def key(a):return np.ascontiguousarray(np.sort(a,axis=1),dtype=np.int64).view(np.dtype([('a','i8'),('b','i8'),('c','i8')])).ravel()
    wk=np.sort(key(W));pressure=np.zeros(3);viscous=np.zeros(3);normal_force=np.zeros(3)
    x,w=np.polynomial.legendre.leggauss(4);x=(x+1)/2;w=w/2
    for start in range(0,len(F),512):
        ids=slice(start,start+512);f=F[ids];tet=E[owner[ids]];Xl=X[tet];Ul=U[tet];nt=nut[tet];Pl=P[tet];m=len(tet);ii=np.arange(m)
        faces=tet[:,local];fk=key(faces.reshape(-1,3));mask=np.isin(fk,wk).reshape(-1,4)
        faceX=X[faces];cr=np.cross(faceX[:,:,1]-faceX[:,:,0],faceX[:,:,2]-faceX[:,:,0]);area=np.linalg.norm(cr,axis=2)/2;norm=cr/(2*area[:,:,None]);norm*=np.where(np.einsum('efa,efa->ef',norm,Xl-faceX[:,:,0])>0,-1.,1.)[:,:,None]
        opp=np.argmax(~np.any(tet[:,:,None]==f[:,None,:],axis=2),axis=1);sel=local[opp];n=norm[ii,opp];a=area[ii,opp]
        inv=np.linalg.inv((Xl[:,1:]-Xl[:,:1]).transpose(0,2,1));g=np.concatenate((-inv.sum(1)[:,None,:],inv),axis=1)
        g0=np.einsum('eia,eib->eab',Ul,g)
        amp=-20/27*np.einsum('efja,efa->ef',Ul[:,local],norm)*mask
        for q1,w1 in zip(x,w):
            for q2,w2 in zip(x,w):
                N=np.zeros((m,4));N[ii[:,None],sel]=[q1,(1-q1)*q2,(1-q1)*(1-q2)]
                gr=np.zeros((m,4,3))
                for j,(i0,i1,i2) in enumerate(local):
                    for aa,bb,cc in ((i0,i1,i2),(i1,i2,i0),(i2,i0,i1)):
                        gr[:,j]+=27*(N[:,bb]*N[:,cc])[:,None]*g[:,aa]
                gu=g0+np.einsum('ef,efa,efb->eab',amp,norm,gr);strain=gu+gu.transpose(0,2,1)-2/3*np.trace(gu,axis1=1,axis2=2)[:,None,None]*np.eye(3)
                pp=np.einsum('ei,ei->e',N,Pl)[:,None]*n
                vv=-(nu+np.einsum('ei,ei->e',N,nt))[:,None]*np.einsum('eab,eb->ea',strain,n)
                weight=(2*w1*w2*(1-q1)*rho*a)[:,None];pressure+=np.sum(weight*pp,axis=0);viscous+=np.sum(weight*vv,axis=0)
                normal_force+=np.sum(weight*np.einsum('ea,ea->e',pp+vv,n)[:,None]*n,axis=0)
    return dict(direct_BF3_pressure_N=pressure,direct_BF3_viscous_N=viscous,direct_BF3_N=pressure+viscous,direct_BF3_normal_N=normal_force)


def drag_lift(d,drag,lift,speed,area,rho):
    if drag[1]==lift[1]:return 'Drag/lift directions must be on different axes.'
    if d['type'] in ('wall_function','slip'):
        key=next((k for k in ('solver_reaction_plus_shear_N','BF3_reaction_plus_saved_shear_N','BF3_direct_plus_saved_shear_N','BF3_normal_plus_model_shear_N','P1_normal_plus_model_shear_N','direct_BF3_N','direct_P1_N') if k in d),'direct_P1_N')
    else:key='direct_BF3_N' if 'direct_BF3_N' in d else 'direct_P1_N'
    f=np.asarray(d[key]);value=lambda axis:f['XYZ'.index(axis[1])]*(1 if axis[0]=='+' else -1)
    D,L=value(drag),value(lift);lines=[f'Drag / lift projections of {key}:',f'Drag ({drag}) = {D:.9g} N',f'Lift ({lift}) = {L:.9g} N']
    if speed.strip() or area.strip():
        try:
            u=float(speed);a=float(area);den=.5*rho*u*u*a
            if not np.isfinite(den) or min(u,a,den)<=0:raise ValueError()
            lines.append(f'CD={D/den:.9g}; CL={L/den:.9g} (user-defined reference area and speed)')
        except (ValueError,TypeError):lines.append('Enter positive reference speed and area to calculate coefficients.')
    return '\n'.join(lines)
