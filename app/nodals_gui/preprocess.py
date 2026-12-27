"""Pure Python case schema and CAD identity contract (SI units)."""
import copy, hashlib, math, re
from pathlib import Path
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def positive(v,label):
    v=float(v)
    if not math.isfinite(v) or v<=0:raise ValueError(label+' must be positive and finite')
    return v


def finite(v,label):
    v=float(v)
    if not math.isfinite(v):raise ValueError(label+' must be finite')
    return v


def check_identity(old,new):
    if old['sha256']!=new['sha256'] or old['gmsh_version']!=new['gmsh_version'] or old['volume']!=new['volume']:
        raise ValueError('CAD file, Gmsh version or volume identity changed; scan again.')
    a={x['tag']:x for x in old['surfaces']};b={x['tag']:x for x in new['surfaces']}
    if a.keys()!=b.keys():raise ValueError('CAD surface IDs changed; scan again.')
    scale=max(np.ptp(np.array(old['bounds']).reshape(2,3),axis=0).max(),1e-12)
    for tag,x in a.items():
        y=b[tag]
        if x['type']!=y['type'] or not np.isclose(x['area'],y['area'],rtol=1e-8,atol=1e-12*scale**2) or not np.allclose(x['center']+x['bounds'],y['center']+y['bounds'],rtol=1e-9,atol=1e-9*scale):
            raise ValueError(f'CAD surface {tag} changed; scan again.')


def patch_specs(meta,assignments,patches,model,h):
    tags={int(x['tag']) for x in meta['surfaces']}
    groups={}
    for tag,name in assignments.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',name):raise ValueError('Patch names must start with a letter and contain only letters, digits and underscores: '+name)
        groups.setdefault(name,[]).append(int(tag))
    if set(map(int,assignments))!=tags or sum(map(len,groups.values()))!=len(tags):raise ValueError('Assign every exterior CAD surface exactly once.')
    if set(groups)!=set(patches):raise ValueError('Patch table does not match the surface assignments.')
    bcs={};sizes={}
    walls={'no_slip'} if model=='laminar' else {'wall_function','slip'}
    for name,p in patches.items():
        typ=p['type'];bc={'type':typ}
        if typ=='velocity_inlet':
            v=[finite(x,'Inlet velocity') for x in p['velocity']]
            if len(v)!=3 or np.linalg.norm(v)==0:raise ValueError('Inlet '+name+' requires a nonzero Cartesian velocity.')
            bc['velocity']=v
            if model!='laminar':bc.update(k=positive(p['k'],'k'),omega=positive(p['omega'],'omega'))
        elif typ=='pressure_outlet':bc['pressure_Pa']=finite(p['pressure_Pa'],'Outlet pressure')
        elif typ in walls:bc['monitor_traction']=bool(p['monitor_traction'])
        else:raise ValueError(f'{typ} is not supported in {model}.')
        s=finite(p.get('size_m',0),'Local mesh size')
        if s<0 or s>h:raise ValueError('Local mesh size must be zero (global) or positive and no larger than global size.')
        sizes[name]=s;bcs[name]=bc
    types={b['type'] for b in bcs.values()}
    if not {'velocity_inlet','pressure_outlet',('no_slip' if model=='laminar' else 'wall_function')}<=types:raise ValueError('Need at least one inlet, outlet and physical wall.')
    return groups,bcs,sizes


def make_case(template,settings,bcs,project):
    """Retain validated numerical defaults, discard old geometry/restart keys."""
    p=Path(project).resolve();c=copy.deepcopy(template);model=settings['model']
    if model not in ('laminar','ktau_sst','komega_sst'):raise ValueError('Unsupported model')
    for key in list(c):
        if key.startswith(('restart','potential_','reference_')) or key in ('inlet_speed','inlet_direction','inlet_k','inlet_tau','inlet_omega','pipe50_diagnostics','body_faces','slant_deg'):
            c.pop(key,None)
    threads=int(settings['threads']);iterations=int(settings['iterations'])
    if not 1<=threads<=256 or iterations<1:raise ValueError('Invalid thread or iteration count')
    c.update(backend='cpu',flow_model=model,turbulence_model='ktau_sst',mesh=str(p/'mesh.npz'),output=str(p/'results'/'flow'),boundaries=bcs,
        density=positive(settings['density'],'Density'),nu=positive(settings['nu'],'Kinematic viscosity'),cpu_threads=threads,host_threads=threads,wall_threads=threads,adaptive_threads=min(threads,8),
        outer_maxiter=iterations,outer_rtol=positive(settings['outer_rtol'],'Outer tolerance'),global_rtol=positive(settings['global_rtol'],'Global tolerance'),fixed_iterations=False,
        initialization='mesh',pipe50_diagnostics=False,live_monitor=False,report_every=10,force_every=20,checkpoint_every=100,vtu_every=100,
        bf3=model!='laminar',bf3_precision='full32',scalar_reconstruction='direct',wall_profile='split',scalar_execution='split',nut_projection='dedicated',
        stabilization_metric='invariant',stabilization_model='bazilevs',wall_quadrature='symmetric_degree6',graddiv=1.,supg=1.,pspg=1.,optimized_quadrature=True,fast_interior=2,
        compact_walls=True,host_parallel=True,host_lean=True,packed_wall_distance=True,momentum_mode='coupled',compact_segregated=False,persistent_flow=False,
        amg_backend='legacy',amg_refresh='cached',amg_rebuild_every=10,amg_smoother='l1jacobi',amg_l1_omega=1.,schur_approximation='block_A',direct_schur=True,nodal_block_backend='native',
        pressure_cache_p1=True,pressure_cache_p2=True,g4b_backend='host',g4c_schur=False,g4c2=False,g4d1=False,relaxation=.7,flow_relaxation=.7,momentum_sweeps=10,momentum_damping=.6,pressure_relaxation=.3,
        pressure_rtol=1e-3,pressure_maxiter=300,simple_rtol=.01,simple_maxiter=1,simple_normalization='global',scalar_rtol=.01,scalar_maxiter=150,archive_checkpoints=False)
    if model=='laminar':c.update(wall_sampling='none',pressure_rtol=1e-6,simple_rtol=1e-4,pressure_relaxation=.5)
    else:
        first=next(b for b in bcs.values() if b['type']=='velocity_inlet');c.update(inlet_k=first['k'],inlet_tau=1/first['omega'])
        lo,hi,tau=[positive(settings[k],k) for k in ('low','high','tau')]
        if hi<=lo or tau<lo:raise ValueError('Adaptive upper y+ must exceed lower y+, and turbulence target must be >= lower y+.')
        mode=settings['sampling']
        if mode not in ('adaptive','centroid'):raise ValueError('Invalid sampling mode')
        if mode=='centroid' and any(b['type']=='slip' for b in bcs.values()):raise ValueError('CPU slip patches require adaptive mode.')
        c.update(wall_sampling=mode,adaptive_spalding_min_yplus=lo,adaptive_spalding_max_yplus=hi,adaptive_tau_yplus=tau,adaptive_geometry_refresh=100,adaptive_centroid_guard=True,adaptive_tau_centroid_guard=True,adaptive_ray_max_m=positive(settings['ray_max'],'Maximum wall ray distance'))
    return c


def remap_nodes(tags,connectivity,width):
    tags=np.asarray(tags,dtype=np.int64);conn=np.asarray(connectivity,dtype=np.int64).reshape(-1,width)
    order=np.argsort(tags);sorted_tags=tags[order];idx=np.searchsorted(sorted_tags,conn)
    if len(np.unique(tags))!=len(tags) or np.any(idx>=len(tags)) or np.any(sorted_tags[idx]!=conn):raise ValueError('Unknown or duplicate Gmsh node tags.')
    return order[idx]
