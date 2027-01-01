# SPDX-License-Identifier: GPL-3.0-or-later
"""Postprocess the saved velocity field on arbitrary Sudo tetrahedra."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from . import sudo_reference as ref
from .unified_core import read, write, LOCAL
from .unified_surface import topology, face_rule
from .unified_benchmark import EDGES
from .unified_sudo import D, RC, PROFILE, UB, validate, inlet

FIT = np.array([1., 2., 5., 10.])
STATIONS = np.r_[-np.pi-1, -np.pi-.5, np.arange(-6,0)*np.pi/6, np.arange(0.,14.01,.5)]


def frame(s):
    """Centre and tangent at signed distance s in diameters from the elbow exit."""
    if s >= 0:
        return np.array([RC, RC+s*D, 0]), np.array([0.,1.,0.])
    if s <= -np.pi:
        return np.array([(s+np.pi)*D,0,0]), np.array([1.,0.,0.])
    theta = (s+np.pi)/2
    return (np.array([RC*np.sin(theta),RC*(1-np.cos(theta)),0]),
            np.array([np.cos(theta),np.sin(theta),0.]))


def wall_coefficients(X,E,u,mesh):
    # Same normal, face ownership and normalized BF3 basis as the force report.
    patches = {name:mesh[name] for name in ('wall_faces','inlet_faces','outlet_faces')}
    F,owner,opp,n,_,labels = topology(X,E,patches)
    ids = dict(labels)['wall_faces']
    coef = np.zeros((len(E),4,3))
    normal = n[ids]
    total = u[F[ids]].sum(1)
    coef[owner[ids],opp[ids]] = (-20/27*np.sum(total*normal,axis=1))[:,None]*normal
    return coef


def bubble_velocity(lam,coef):
    return np.einsum('...j,...jk->...k',27*np.prod(lam[...,LOCAL],axis=-1),coef)


def section(X, E, u, s, ub, coef=None, cells=None, p2=None):
    """Cut once per cell. Integrate squared transverse velocity on each triangle.

    Include the plane in the low half-space to count coincident mesh faces once.
    Sorting the 3/4 edge hits also handles repeated endpoints, which contribute
    zero area. Positions and velocities use outward, vertical, axial coordinates.
    """
    origin, t = frame(s)
    basis = np.array([[t[1],-t[0],0.],[0.,0.,1.],t])
    d = (X[:,0]-origin[0])*t[0] + (X[:,1]-origin[1])*t[1]
    d[np.abs(d)<1.e-11*D] = 0
    side = (d>0)[E]
    ids = np.flatnonzero(side.any(1) & ~side.all(1))
    area = flux = integral = 0.
    a,b = EDGES.T
    for start in range(0,len(ids),16384):
        batch = ids[start:start+16384]
        e = E[batch]
        p = (X[e]-origin) @ basis[:2].T
        v = (u[e] if cells is None else cells[batch]) @ basis.T
        da, db = d[e[:,a]], d[e[:,b]]
        cut = (da>0)!=(db>0)
        w = np.divide(da, da-db, out=np.zeros_like(da), where=cut)[:,:,None]
        points = p[:,a]+w*(p[:,b]-p[:,a])
        values = v[:,a]+w*(v[:,b]-v[:,a])
        mid = (points*cut[:,:,None]).sum(1)/cut.sum(1)[:,None]
        q = points-mid[:,None,:]
        order = np.argsort(np.where(cut,np.arctan2(q[:,:,1],q[:,:,0]),10),axis=1)[:,:4]
        corners = np.take_along_axis(points,order[:,:,None],axis=1)
        speeds = np.take_along_axis(values,order[:,:,None],axis=1)
        if coef is not None:
            active = np.ones(len(batch),bool) if p2 is not None else np.any(coef[batch],axis=(1,2))
            eye = np.eye(4)
            lam = eye[a]+w*(eye[b]-eye[a])
            lam = np.take_along_axis(lam,order[:,:,None],axis=1)
        for j in (1,2):
            rows = cut.sum(1)>=j+2
            tri = corners[rows][:,[0,j,j+1]]
            vel = speeds[rows][:,[0,j,j+1]]
            l,r = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
            weights = .5*abs(l[:,0]*r[:,1]-l[:,1]*r[:,0])
            cross = vel[:,:,:2]
            q2 = ((cross**2).sum((1,2))+(cross.sum(1)**2).sum(1))/12.
            axial = vel[:,:,2].mean(1)
            if coef is not None and active[rows].any():
                # Cubic bubble on a cut, degree six after squaring. The
                # 4-by-4 Duffy rule includes one additional Jacobian power.
                select = active[rows]
                c = coef[batch[rows][select]] @ basis.T
                N = lam[rows][select][:,[0,j,j+1]]
                if p2 is not None:
                    from p2p1.fields import edge_basis
                    edge=p2.excess(batch[rows][select]) @ basis.T
                vt = vel[select]
                axial[select] = 0.
                q2[select] = 0.
                for bary,weight in face_rule(4):
                    value = bary @ vt + bubble_velocity(bary @ N,c)
                    if p2 is not None:
                        value+=np.einsum('ij,ijk->ik',edge_basis(bary@N),edge)
                    axial[select] += weight*value[:,2]
                    q2[select] += weight*np.sum(value[:,:2]**2,axis=1)
            area += weights.sum()
            flux += weights @ axial
            integral += weights @ q2
    if not np.isfinite([area,flux,integral]).all() or area<=0:
        raise ValueError(f'Invalid section at {s:g}D')
    return dict(s_D=float(s), area_m2=float(area), flux_m3_s=float(flux),
                Is=float(integral/(area*ub**2)))


def vertical(X,E,u,s,ub,z,coef=None,cells=None,p2=None):
    """Locate the original tets on a vertical diameter, with no extrapolation."""
    center,_ = frame(s)
    ids = np.arange(len(E))
    for axis in (0,1):
        p = X[:,axis][E[ids]]
        ids = ids[(p.min(1)<=center[axis]+1e-11*D)&(p.max(1)>=center[axis]-1e-11*D)]
    e = E[ids]
    if not len(e):
        raise ValueError(f'No cells at the {s:g}D vertical diameter')
    pos = X[e]
    inv = np.linalg.inv(pos[:,1:]-pos[:,:1])
    # Barycentric coordinates along this line are affine functions of z.
    c = np.einsum('ij,ijk->ik',center-pos[:,0],inv)
    slope = D*inv[:,2,:]
    out = np.full(len(z),np.nan)
    for i,height in enumerate(z):
        b = c+height*slope
        margin = np.minimum(b.min(1),1.-b.sum(1))
        k = margin.argmax()
        if margin[k]>=-1.e-8:
            weights = np.r_[1.-b[k].sum(),b[k]]
            v = weights @ (u[e[k]] if cells is None else cells[ids[k]])
            if coef is not None:
                v += bubble_velocity(weights,coef[ids[k]])
            if p2 is not None:
                from p2p1.fields import edge_basis
                v+=edge_basis(weights)@p2.excess(ids[k])
            out[i] = v[1]/ub
    return out


def fit(x, y):
    sampled = np.interp(FIT,x,y)
    if np.any(sampled<=0) or not np.isfinite(sampled).all():
        return None
    slope, offset = np.polyfit(FIT,np.log(sampled),1)
    return dict(C=float(np.exp(offset)),beta=float(-slope))


def references():
    sx,sy = np.array(ref.SUDO_I).T
    kx,ky = np.array(ref.KIM_I).T
    return sx,sy,sy/np.interp(0.,sx,sy),kx,ky


def profiles(X,E,u,ub,coef=None,cells=None,p2=None):
    curves, matched, errors = [],[],[]
    z = np.unique(np.r_[np.linspace(-.5,.5,201),ref.SUDO_Z,ref.KIM_Z])
    for s in ref.STATIONS:
        vel = vertical(X,E,u,s,ub,z,coef,cells,p2)
        pred = vel[np.searchsorted(z,ref.SUDO_Z)]
        if not np.all(np.isfinite(pred)):
            raise ValueError(f'Missing Sudo points at {s}D. Refine the pipe circumference.')
        exp = np.array(ref.SUDO_U[s])
        kim = np.interp(ref.SUDO_Z,ref.KIM_Z,ref.KIM_U[s])
        differences = np.array([pred-exp,kim-exp,pred-kim])
        errors.append(100*np.sqrt((differences**2).mean(1)))
        matched.extend([s,*row] for row in zip(ref.SUDO_Z,exp,pred,kim))
        curves.extend([s,zz,v] for zz,v in zip(z,vel) if np.isfinite(v))
    scores = [[s,*r] for s,r in zip(ref.STATIONS,errors)]
    scores.append(['all',*np.sqrt(np.mean(np.square(errors),axis=0))])
    return curves,matched,scores


def compute(mesh, cp, cfg, result):
    bc = validate(cfg,mesh,cfg.get('benchmark_spec'))
    if bc.get('profile')!=PROFILE:
        raise ValueError('Expected a radial one-seventh Sudo inlet')
    X, E = mesh['X'], mesh['E']
    if not np.array_equal(cp['X'],X) or not np.array_equal(cp['E'],E):
        raise ValueError('Saved solution and prepared mesh differ')
    u = np.asarray(cp['u'],float)
    if u.shape!=X.shape or not np.isfinite(u).all():
        raise ValueError('Invalid saved nodal velocity')
    expected, areas = inlet(mesh,bc['speed_m_s'])
    faces = mesh['inlet_faces']
    nodes = np.unique(faces)
    if not np.allclose(u[nodes],expected[nodes],atol=2.e-6*bc['speed_m_s'],rtol=2.e-5):
        raise ValueError('Checkpoint differs from the normalized one-seventh inlet. Check the selected solver and inlet.')
    qin = float(areas @ u[faces,0].mean(1))
    ub = qin/areas.sum()
    re = ub*D/cfg['nu']
    coef = cells = p2 = None
    field = 'Nodal P1'
    if cfg.get('wall_normal')=='dcc':
        cells = np.asarray(cp['u_physical_cells'],float)
        if cells.shape!=(len(E),4,3) or not np.isfinite(cells).all():
            raise ValueError('Invalid physical DCC checkpoint field')
        field = 'Physical DCC'
    elif cfg.get('resident_engine')=='p2p1':
        from p2p1.fields import Field
        p2=Field(cp)
        coef=p2.coefficients()
        field='P2 + wall BF3'
    elif cfg.get('resident_engine')=='brp0':
        from brp0.fields import coefficients
        coef=coefficients(cp)
        field='BR/P0'
    elif cfg.get('bf3',True):
        coef = wall_coefficients(X,E,u,mesh)
        field = 'P1 + BF3'
    rows = [section(X,E,u,s,ub,coef,cells,p2) for s in STATIONS]
    ex = next(row['Is'] for row in rows if row['s_D']==0)
    if ex<=0:
        raise ValueError('Zero exit secondary intensity. Save a developed velocity field before normalizing decay.')
    for row in rows:
        row.update(Is_over_Is0=row['Is']/ex,flux_error_pct=100*(row['flux_m3_s']/qin-1))
    x = STATIONS
    y = np.array([r['Is_over_Is0'] for r in rows])
    sx,sy,sn,kx,ky = references()
    fits = dict(LiteSolve=fit(x,y), Sudo=fit(sx,sn), Kim_RNG=fit(kx,ky))
    warnings = []
    converged = bool(result.get('converged')) and int(result.get('steps',cp['it']))==int(cp['it'])
    if not converged:
        warnings.append('Unconverged checkpoint. Treat comparisons as diagnostics.')
    if abs(re/60000-1)>.001 or abs(ub/UB-1)>.001:
        warnings.append('Flow differs from the archived Re 60,000, 8.7 m/s setup.')
    peak = max(abs(r['flux_error_pct']) for r in rows)
    if peak>1:
        warnings.append(f'Largest section flux deviation is {peak:.2f}% of inlet flow.')
    if any(abs(r['area_m2']/(math.pi*D**2/4)-1)>.05 for r in rows):
        warnings.append('A section differs from the nominal area by over 5%. Refine the mesh.')
    if not fits['LiteSolve']:
        warnings.append('Zero intensity at a fit station. Exponential fit unavailable.')
    curves, matched, scores = profiles(X,E,u,ub,coef,cells,p2)
    summary = dict(benchmark=cfg['benchmark_spec'], checkpoint_step=int(cp['it']),
                   converged=converged, bulk_m_s=ub, Re=re,
                   reported_centroid_yplus=result.get('yp'), inlet_flux_m3_s=qin,
                   max_flux_error_pct=peak, Is0=ex, Is10_over_Is0=float(np.interp(10,x,y)),
                   exit_error_pct=100*(ex/np.interp(0,sx,sy)-1),fits=fits,fit_s_D=FIT.tolist(),
                   velocity_rmse_pct_Ub=scores, warnings=warnings,
                   field=field,
                   references='Approximate digitizations. Sudo (1998) Fig. 9 and Kim et al. (2014) Figs. 6 and 17. DOI 10.1080/19942060.2014.11015509')
    for name,rx,ry in [('Sudo',sx,sn),('Kim_RNG',kx,ky)]:
        summary['rmse_decay_vs_'+name] = float(np.sqrt(np.mean((np.interp(FIT,x,y)-np.interp(FIT,rx,ry))**2)))
        summary['beta_error_pct_vs_'+name] = 100*(fits['LiteSolve']['beta']/fits[name]['beta']-1) if fits['LiteSolve'] else None
    return summary, rows, curves, matched


def draw(dest, data, rows, curves):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    ink,blue,orange,teal = '#17364a','#0068af','#c65016','#008575'
    note = f"Re {data['Re']:,.0f}   •   Iteration {data['checkpoint_step']:,}"
    if not data['converged']:
        note += '   •   Interim' if data.get('final_checkpoint') is False else '   •   Diagnostic only'
    def panel(title,n):
        f = Figure(figsize=(14,6.3),facecolor='white')
        FigureCanvasAgg(f)
        f.text(.065,.925,title,color=ink,size=19,weight='bold')
        f.text(.97,.93,note,ha='right',color=ink,size=11)
        axes = f.subplots(1,n,sharex=n==5,sharey=n==5)
        f.subplots_adjust(left=.073,right=.97,top=.79,bottom=.22,wspace=.21)
        for ax in axes:
            ax.grid(color='#dae4e9',lw=.7)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(labelsize=9,colors=ink)
        return f,axes
    sx,sy,sn,kx,ky = references()
    x = np.array([r['s_D'] for r in rows])
    y = np.array([r['Is'] for r in rows])
    f,(a,b) = panel('Sudo bend   /   Secondary flow',2)
    a.plot(x,y,color=blue,lw=2.4,label=f"LiteSolve-A    exit {data['Is0']:.5f}")
    a.scatter(sx,sy,color=orange,zorder=4,label='Sudo measurements    exit 0.04960')
    a.axvspan(-np.pi,0,color='#dce8f2',alpha=.55)
    a.set(xlabel='Distance from bend exit  s/D',ylabel='Secondary intensity  Iₛ')
    a.set_title('Absolute intensity through the bend',loc='left',weight='bold',color=ink)
    a.legend(frameon=False)
    b.set_title('Downstream decay relative to exit',loc='left',weight='bold',color=ink)
    line = np.linspace(1.,10.,150)
    for key,label,rx,ry,color,style in [
            ('LiteSolve','LiteSolve-A',x,y/data['Is0'],blue,'-'),
            ('Sudo','Sudo',sx,sn,orange,'o'),
            ('Kim_RNG','Kim RNG k–ε',kx,ky,teal,'--')]:
        model = data['fits'][key]
        suffix = f"    β = {model['beta']:.4f}" if model else ''
        select = rx>=0
        b.plot(rx[select],ry[select],style,color=color,lw=2.3,ms=5,label=label+suffix)
        if model:
            b.plot(line,model['C']*np.exp(-model['beta']*line),':',color=color,lw=1.8)
    b.legend(frameon=False)
    b.set(xlabel='Distance from bend exit  s/D',ylabel='Iₛ / Iₛ at exit',xlim=(-.2,14.2))
    f.text(.065,.095,'Dotted lines show C exp(−β s/D) fitted at 1, 2, 5 and 10D. Shading marks the elbow.',color=ink,size=11)
    f.text(.065,.043,data['field']+' velocity. Reference points digitized from Sudo et al. (1998), Fig. 9 and Kim et al. (2014), Fig. 17.',color=ink)
    f.savefig(dest/'decay.png',dpi=155)
    f,axes = panel('Sudo bend   /   Downstream axial velocity',5)
    c = np.asarray(curves)
    for ax,s,score in zip(axes,ref.STATIONS,data['velocity_rmse_pct_Ub']):
        r = c[c[:,0]==s]
        ax.plot(r[:,2],r[:,1],color=blue,lw=2.4)
        ax.plot(ref.KIM_U[s],ref.KIM_Z,'--',color=teal,lw=2.)
        ax.scatter(ref.SUDO_U[s],ref.SUDO_Z,facecolor='white',edgecolor=orange,s=28,lw=1.5,zorder=4)
        ax.set_title(f'{s}D',loc='left',weight='bold',color=ink)
        ax.set(ylim=(-.5,.5),yticks=[-.5,-.25,0,.25,.5])
        ax.axvline(1,ls=':',color='#879ba8')
        ax.text(.5,-.14,f'{score[1]:.2f}%    /    {score[2]:.2f}%',transform=ax.transAxes,ha='center',color=ink,weight='bold')
    axes[0].set_ylabel('Vertical position   z/D')
    f.legend(handles=[Line2D([],[],color=blue,lw=2.4,label='LiteSolve-A'),
                      Line2D([],[],color=teal,lw=2,ls='--',label='Kim et al. standard k–ε'),
                      Line2D([],[],mec=orange,mfc='white',ls='',marker='o',label='Sudo measurements')],
             loc='upper center',bbox_to_anchor=(.5,.9),frameon=False,ncol=3)
    f.text(.067,.087,'Horizontal axis   Uₛ / Uᵦ       •       Below each panel   LiteSolve-A / Kim RMSE against Sudo as % of bulk speed',color=ink,size=11)
    f.text(.067,.04,'Vertical centre cuts of '+data['field']+' velocity. Approximate reference digitizations from Kim, Yadav & Kim (2014), Fig. 6.',color=ink)
    f.savefig(dest/'profiles.png',dpi=155)


def report(run):
    run = Path(run).expanduser().resolve()
    cfg = read(run/'case.json')
    result = read(run/'result.json') if (run/'result.json').is_file() else {}
    with np.load(run/Path(cfg['mesh']),allow_pickle=False) as mesh, np.load(run/'checkpoint.npz',allow_pickle=False) as cp:
        data, rows, curves, matched = compute(mesh,cp,cfg,result)
    dest = run/'sudo_reports'/f"it_{data['checkpoint_step']:06d}"
    write_report(dest,data,rows,curves,matched)
    tmp = run/'sudo_report.tmp.json'
    write(tmp,dict(directory=str(dest.relative_to(run))))
    tmp.replace(run/'sudo_report.json')
    print('SUDO_REPORT',dest,flush=True)
    return data


def write_report(dest,data,rows,curves,matched):
    dest.mkdir(parents=True,exist_ok=True)
    draw(dest,data,rows,curves)
    sx,sy,sn,kx,ky = references()
    matched_decay = np.c_[FIT,np.interp(FIT,STATIONS,[r['Is_over_Is0'] for r in rows]),
                          np.interp(FIT,sx,sn),np.interp(FIT,kx,ky)]
    for name,header,values in [
        ('matched_decay',['s_D','LiteSolve_Is_Is0','Sudo_Is_Is0','Kim_RNG_Is_Is0'],matched_decay),
        ('sections',list(rows[0]),[r.values() for r in rows]),
        ('profiles',['s_D','z_D','LiteSolve_U_Ub'],curves),
        ('matched',['s_D','z_D','Sudo_U_Ub','LiteSolve_U_Ub','Kim_U_Ub'],matched),
        ('rmse',['s_D','LiteSolve_vs_Sudo_pct_Ub','Kim_vs_Sudo_pct_Ub','LiteSolve_vs_Kim_pct_Ub'],data['velocity_rmse_pct_Ub']),
        ('decay_fits',['dataset','C','beta'],[[k,v['C'],v['beta']] for k,v in data['fits'].items() if v])]:
        with (dest/(name+'.csv')).open('w',newline='') as stream:
            w = csv.writer(stream)
            w.writerow(header)
            w.writerows(values)
    write(dest/'summary.json',data)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    report(parser.parse_args().run)
