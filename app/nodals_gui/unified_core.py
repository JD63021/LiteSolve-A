# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure data contract for both Expert and Stepwise workflows. SI units."""
import json, math, re, hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
MODES={'segregated':('simple','simple','full',False), 'simple_lower':('fgmres','simple','lower',False), 'simple_full':('fgmres','simple','full',False),'pcd_lower':('fgmres','pcd','lower',False),'pcd_full':('fgmres','pcd','full',False),'hybrid':('fgmres','pcd','full',True),'fast':('fgmres','simple','full',False)}
MODES.update(p2p1=('simple','simple','full',False),brp0=('fgmres','full_schur','vanka',False),mpi_simple=('simple','simple','full',False),perf13_simple=('simple','simple','full',False),resident_simple=('simple','simple','full',False),resident_coupled=('fgmres','simple','full',False))
DEFAULT=dict(tau_floor_s=1e-12,physics='laminar',scheme='steady',mode='simple_full',wall='dcc',backend='gpu',gpu=1,threads=16,density=1.,nu=.01,outer=800,outer_tol=1e-5,global_tol=1e-3,fg_tol=1e-3,fg_cap=240,restart=24,smoother='l1jacobi',fast_smoother='point',relax=.7,dt=5.,end=50.,picard_tol=1e-4,picard_cap=25,report=5,vtu=10,pcd_tol=1e-7)

def read(p):
    data=json.loads(Path(p).read_text())
    # Older case files used numbered verification IDs. Map those only in
    # memory. Geometry, pressure and fluid checks still apply when reopened.
    if isinstance(data,dict) and isinstance(data.get('benchmark_spec'),dict):
        spec=data['benchmark_spec']
        key=str(spec.get('id',''))
        if re.fullmatch(r'[a-z]{4}003_pipe_500D',key) and spec.get('length_D')==500:
            from . import pipe_500d
            spec['id']=pipe_500d.ID
            if str(spec.get('source','')).startswith('https://'):
                spec['source']=pipe_500d.SOURCE
        elif re.fullmatch(r'enayet_[a-z]{4}030',key) and spec.get('Re')==43000 and isinstance(spec.get('mesh'),dict):
            spec['id']='enayet_bend_90'
    return data

def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def positive(x,label):
    v=float(x)
    if not math.isfinite(v) or v<=0:raise ValueError(label+' must be positive and finite')
    return v

def integer(x,label,lo,hi):
    v=positive(x,label)
    if v!=int(v) or not lo<=v<=hi:raise ValueError(f'{label}: integer {lo}–{hi} required')
    return int(v)

def audit_mesh(X,E,faces):
    X=np.asarray(X,float);E=np.asarray(E)
    if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all():raise ValueError('Invalid mesh coordinates')
    if E.ndim!=2 or E.shape[1]!=4 or E.dtype.kind not in 'iu' or not len(E) or E.min()<0 or E.max()>=len(X):raise ValueError('Only linear tetrahedra supported')
    E=E.astype(np.int32,copy=True);det=np.linalg.det(X[E[:,1:]]-X[E[:,:1]])
    if not np.isfinite(det).all() or np.any(det==0):raise ValueError('Degenerate cell')
    E[det<0,1:3]=E[det<0,1:3][:,::-1];vol=abs(det)/6
    if len(np.unique(np.sort(E,axis=1),axis=0))!=len(E):raise ValueError('Duplicate tetrahedra')
    keys=np.sort(E[:,LOCAL].reshape(-1,3),axis=1);order=np.lexsort(keys.T[::-1]);keys=keys[order];same=(keys[1:]==keys[:-1]).all(1)
    if (same[1:]&same[:-1]).any():raise ValueError('Nonmanifold mesh')
    ext=~(np.r_[False,same]|np.r_[same,False]);F=keys[ext];owners=order[ext]//4
    i=order[:-1][same]//4;j=order[1:][same]//4
    if connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(E),len(E))).tocsr(),directed=False,return_labels=False)!=1:raise ValueError('Fluid region must be connected')
    if not faces:raise ValueError('No named boundary faces')
    lookup={tuple(x):i for i,x in enumerate(F)};used=np.zeros(len(F),bool);report={};normalized={}
    for name,f in faces.items():
        f=np.asarray(f)
        if f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(X):raise ValueError('Invalid face '+str(name))
        try:ids=np.array([lookup[tuple(v)] for v in np.sort(f,axis=1)])
        except KeyError as e:raise ValueError('Non-exterior triangle in '+str(name)) from e
        if len(np.unique(ids))!=len(ids) or used[ids].any():raise ValueError('Overlapping exterior patches: '+str(name))
        used[ids]=True;f=F[ids];normalized[str(name)]=f
        tri=X[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);mag=np.linalg.norm(cross,axis=1)
        if np.any(mag<=0):raise ValueError('Degenerate surface triangle')
        d=abs(np.einsum('ij,ij->i',X[E[owners[ids]]].mean(1)-tri[:,0],cross/mag[:,None]));report[str(name)]=dict(triangles=len(f),area=float(mag.sum()/2),centroid_distance_m=[float(q) for q in np.quantile(d,[0,.5,1])])
    if not used.all():raise ValueError(f'{(~used).sum()} exterior triangles not assigned: crack or incomplete boundary')
    # Check orientation consistency on internal faces, not just face counts.
    oriented=E[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)[order].astype(np.int64)
    sign=np.where((oriented[:,1]<oriented[:,0])^(oriented[:,2]<oriented[:,0])^(oriented[:,2]<oriented[:,1]),-1,1)
    if np.any(same&(sign[:-1]==sign[1:])):raise ValueError('Inconsistent interior orientation')
    pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]);l2=((X[E[:,pairs[:,0]]]-X[E[:,pairs[:,1]]])**2).sum((1,2));quality=12*(3*vol)**(2/3)/l2
    if not np.isfinite(quality).all() or min(quality)<=0:raise ValueError('Invalid cell quality')
    return E,normalized,dict(nodes=len(X),tets=len(E),volume_m3=float(vol.sum()),min_quality=float(min(quality)),median_quality=float(np.median(quality)),faces=report)

def load_npz(path,boundaries=None,scale=1.):
    with np.load(path,allow_pickle=False) as m:
        X=m['X']*positive(scale,'Scale');E=m['E'];faces={}
        if boundaries:
            for n,b in boundaries.items():
                prefix={'velocity_inlet':'inlet_patch_','pressure_outlet':'outlet_patch_'}.get(b['type'],'patch_');faces[n]=m[prefix+n]
        else:
            for k in m.files:
                for pre in ('patch__','inlet_patch_','outlet_patch_','patch_','face_'):
                    if k.startswith(pre):
                        name=k[len(pre):]
                        if name in faces:raise ValueError('Duplicate patch '+name)
                        faces[name]=m[k];break
    return X,E,faces

def save_raw(path,X,E,faces):np.savez_compressed(path,X=X,E=E,**{'face_'+str(k):v for k,v in faces.items()})
def group_faces(faces,assign,conditions,physics):
    if set(faces)!=set(assign):raise ValueError('Assign every mesh face exactly once')
    groups={}
    for f,n in assign.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}',str(n)):raise ValueError('Use patch names such as wall_1 (letters, digits, underscores)')
        groups.setdefault(n,[]).append(faces[f])
    if set(groups)!=set(conditions):raise ValueError('Update boundary table after grouping')
    bcs={}
    for n,b in conditions.items():
        typ=b['type']
        if typ=='inlet':
            bcs[n]=dict(type='velocity_inlet',speed_m_s=positive(b['speed'],'Inlet speed'),normalize_flux=True)
            if physics=='rans':bcs[n].update(k=positive(b['k'],'k'),omega=positive(b['omega'],'omega'))
        elif typ=='outlet':
            p=float(b['pressure']);
            if not math.isfinite(p):raise ValueError('Outlet traction must be finite')
            bcs[n]=dict(type='pressure_outlet',pressure_Pa=p)
        elif typ=='slip' and physics=='rans':bcs[n]=dict(type='slip')
        elif typ=='wall':bcs[n]=dict(type='wall_function' if physics=='rans' else 'no_slip',monitor_traction=True)
        else:raise ValueError('Unsupported boundary '+str(typ))
    if not {'velocity_inlet','pressure_outlet',('wall_function' if physics=='rans' else 'no_slip')}<=set(b['type'] for b in bcs.values()):raise ValueError('Need at least one inlet, outlet and wall')
    return {n:np.concatenate(f) for n,f in groups.items()},bcs

def configure(base,s,bcs,mesh,output):
    if s.get('mode')=='p2p1':
        from p2p1.settings import DEFAULTS
        s={**DEFAULTS,**s}
    if s.get('mode')=='brp0':
        from brp0.settings import DEFAULTS
        s={**DEFAULTS,**s}
    s={**DEFAULT,**s};physics=s['physics'];scheme=s['scheme'];mode=s['mode']
    if physics not in ('laminar','rans') or scheme not in ('steady','bdf1','bdf2') or mode not in MODES:raise ValueError('Invalid physics/solver choice')
    resident=mode in ('resident_simple','resident_coupled','perf13_simple')
    mpi=mode=='mpi_simple'
    if mpi!=(s['backend']=='mpi'):
        raise ValueError('Choose CPU MPI SIMPLE with the MPI backend')
    if mpi and (physics!='rans' or scheme!='steady' or s['wall']!='bf3'):
        raise ValueError('CPU MPI SIMPLE requires steady RANS and BF3')
    if resident:
        if physics!='rans' or scheme!='steady' or s['backend']!='gpu' or s['wall']!='bf3':raise ValueError('Resident SIMPLE requires steady RANS, GPU and BF3 centroid wall correction')
        if int(s['outer'])<4 or int(s['restart'])>64:raise ValueError('Resident solver needs outer cap >=4 and restart <=64')
    if resident or mpi:
        ins=[v for v in bcs.values() if v['type']=='velocity_inlet']
        if any(float(v.get('pressure_Pa',0.))!=0. for v in bcs.values() if v['type']=='pressure_outlet'):raise ValueError('Benchmark solver: only zero outlet traction; select assembled for independent pressures')
        if ins and any(not math.isclose(float(v['k']),float(ins[0]['k']),rel_tol=1e-12) or not math.isclose(float(v['omega']),float(ins[0]['omega']),rel_tol=1e-12) for v in ins):raise ValueError('Benchmark solver requires common inlet k and omega')
    if physics=='rans' and (scheme!='steady' or mode in ('fast','pcd_lower','pcd_full')):raise ValueError('RANS supports steady SIMPLE or hybrid only in this GUI')
    if scheme!='steady' and mode=='segregated':raise ValueError('Transient requires coupled flow solver')
    if mode=='fast' and (scheme=='steady' or physics!='laminar'):raise ValueError('Fast monolithic is transient laminar only')
    if scheme!='steady' and mode in ('pcd_lower','pcd_full'):raise ValueError('Transient GUI supports validated SIMPLE and hybrid modes')
    if s['backend'] not in ('cpu','gpu','mpi') or s['wall'] not in ('bf3','dcc') or s['smoother'] not in ('l1jacobi','mcgs') or s['fast_smoother'] not in ('point','block','asm'):raise ValueError('Unsupported backend/smoother')
    def tol(k):
        v=positive(s[k],k)
        if v>=1:raise ValueError(k+' must be <1')
        return v
    solver,schur,factor,clean=MODES[mode];c=dict(base)
    for key in ('reference','inlet_speed','restart_checkpoint','potential_initial_file','initial_file','section_nodes','adaptive_sampling','flow_m3_s'):c.pop(key,None)
    threads=integer(s['threads'],'threads',1,256);rel=positive(s['relax'],'Relaxation');
    if rel>1:raise ValueError('Relaxation must be <=1')
    c.update(flow_model=physics,time_scheme=scheme,flow_solver=solver,schur=schur,factorization=factor,pcd_cleanup=clean,pcd_aux_solver='vcycle' if clean else 'pcg',pcd_aux_rtol=tol('pcd_tol'),backend=s['backend'],mesh=str(Path(mesh).resolve()),output=str(Path(output).resolve()),boundaries=bcs,density=positive(s['density'],'Density'),nu=positive(s['nu'],'Viscosity'),initialization='mesh',wall_sampling='centroid' if physics=='rans' else 'none',wall_normal=s['wall'] if physics=='rans' else 'bf3',bf3=physics=='rans',outer_maxiter=integer(s['outer'],'Outer cap',1,1000000),outer_rtol=tol('outer_tol'),global_rtol=tol('global_tol'),flow_relaxation=rel,relaxation=rel,fgmres_rtol=tol('fg_tol'),fgmres_maxiter=integer(s['fg_cap'],'FG cap',1,10000),fgmres_restart=integer(s['restart'],'Restart',2,128),cpu_threads=threads,host_threads=threads,wall_threads=threads,adaptive_threads=min(threads,8),unified_amg='nodals',unified_amg_smoother=s['smoother'],amg_backend='legacy',amg_refresh='cached',fixed_iterations=False,allow_linear_miss=False,live_monitor=False,pipe50_diagnostics=False,g4b_backend='host',g4c2=False,g4d1=False,g4c_schur=False,compact_segregated=False,persistent_flow=False,report_every=integer(s['report'],'Report interval',1,100000),vtu_every=integer(s['vtu'],'VTU interval',1,100000),force_every=20,checkpoint_every=integer(s.get('checkpoint_every',50),'Checkpoint interval',1,1000000),coupled_amg_cycles=1,coupled_amg_rebuild=10,coupled_momentum_sweeps=4,coupled_momentum_damping=.8,transient_backend='fast_mono' if mode=='fast' else 'assembled')
    if physics=='rans':
        first=next(b for b in bcs.values() if b['type']=='velocity_inlet');c.update(inlet_k=first['k'],inlet_tau=1/first['omega'],scalar_rtol=1e-3,scalar_maxiter=150)
    else:c.update(pressure_cache_p1=False,pressure_cache_p2=False,scalar_execution='mixed',nut_projection='baseline')
    if scheme!='steady':
        dt=positive(s['dt'],'Time step');end=positive(s['end'],'End time');steps=round(end/dt)
        if steps<1 or steps>1000000 or not math.isclose(end/dt,steps,rel_tol=0,abs_tol=1e-8):raise ValueError('End time must be an integer multiple of dt')
        c.update(dt=dt,n_steps=steps,picard_rtol=tol('picard_tol'),picard_atol=1e-10,picard_maxiter=integer(s['picard_cap'],'Picard cap',1,1000),transient_initial='rest',transient_relaxation=1.,fast_smoother=s['fast_smoother'],fast_interp_width=2,fast_refresh=0,fast_restart=c['fgmres_restart'],fast_cuda_graph=True,verbose_picard=False,audit_steady_assembly=True)
    if mpi:
        from cpu_mpi.settings import configure_mpi
        return configure_mpi(c,s.get('mpi_controls'))
    if mode=='p2p1':
        from p2p1.settings import configure as p2_config
        return p2_config(c,s)
    if mode=='brp0':
        from brp0.settings import configure as br_config
        return br_config(c,s)
    if resident:
        c['tau_floor_s']=positive(s.get('tau_floor_s',DEFAULT['tau_floor_s']),'τ floor [s]')
        if not 1.e-19 < c['tau_floor_s'] < 1.e4:
            raise ValueError('Use a τ floor above 1e-19 and below 1e4 seconds. Try 1e-12.')
        c.update(resident_engine='perf13' if mode=='perf13_simple' else 'perf10',
                 resident_linear='fgmres' if mode=='resident_coupled' else 'simple')
        if mode=='perf13_simple':
            c.update(perf11_fp32=True,wall_quadrature='duffy_27_36',stabilization_metric='legacy')
    else:
        c.pop('tau_floor_s',None);c.pop('resident_engine',None);c.pop('resident_linear',None)
    return c

def default_group(name):
    name=str(name);low=name.lower()
    kind='inlet' if low.startswith('in') else 'outlet' if low.startswith('out') else 'wall'
    safe=re.sub('[^A-Za-z0-9_]','_',name)
    if not safe or not safe[0].isalpha():safe='wall_'+safe
    return safe,kind

def mesh_fingerprint(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
