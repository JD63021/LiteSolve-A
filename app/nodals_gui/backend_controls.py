"""Case options for the actual generalized CPU and fused wall-SST GPU runners."""
from pathlib import Path
from . import preprocess

# Coupled MCGS predictor: no independent momentum rtol on this path.
# Both turbulence equations share a scalar rtol/cap in the actual runners.
CONTROLS = (
    ('momentum_sweeps', 'Momentum MCGS sweeps', '10', 'int', 'common'),
    ('momentum_damping', 'Momentum sweep damping', '0.6', 'unit', 'common'),
    ('pressure_rtol', 'Pressure PCG relative tolerance', '0.001', 'rtol', 'common'),
    ('pressure_maxiter', 'Pressure PCG iteration cap', '300', 'int', 'common'),
    ('pressure_relaxation', 'Pressure correction relaxation', '0.3', 'unit', 'common'),
    ('flow_relaxation', 'Outer flow relaxation', '0.7', 'unit', 'common'),
    ('simple_rtol', 'Inner SIMPLE relative tolerance', '0.01', 'rtol', 'common'),
    ('simple_maxiter', 'Inner SIMPLE cycle cap', '1', 'int', 'common'),
    ('amg_rebuild_every', 'AMG rebuild interval', '10', 'int', 'common'),
    ('scalar_rtol', 'k and τ/ω BiCGStab tolerance', '0.01', 'rtol', 'rans'),
    ('scalar_maxiter', 'k and τ/ω iteration cap', '150', 'int', 'rans'),
    ('relaxation', 'Turbulence relaxation', '0.7', 'unit', 'rans'),
    ('adaptive_geometry_refresh', 'Adaptive geometry refresh interval', '100', 'int', 'adaptive'),
    ('adaptive_threads', 'Adaptive sampling host threads', '8', 'int', 'adaptive'),
    ('scalar_fgs_sweeps', 'Scalar MCFGS preconditioner sweeps', '1', 'int', 'fgs'),
    ('amg_sweeps', 'PMIS AMG smoothing sweeps', '1', 'int', 'gpu'),
    ('amg_jacobi_omega', 'PMIS AMG Jacobi damping', '0.7', 'unit', 'gpu'),
    ('amg_l1_omega', 'CPU AMG L1-Jacobi damping', '1.0', 'unit', 'cpu'),
    ('amg_terminal', 'PMIS coarse-grid threshold', '128', 'int', 'gpu'),
    ('force_every', 'Wall traction reporting interval', '10', 'int', 'common'),
)


def supported(backend, model):
    return (backend == 'cpu' and model in ('laminar', 'ktau_sst') or
            backend == 'gpu' and model in ('ktau_sst', 'komega_sst'))


def active(kind, backend, model, sampling, precond):
    return (kind == 'common' or kind == 'rans' and model != 'laminar' or
            kind == 'adaptive' and model != 'laminar' and sampling == 'adaptive' or
            kind == 'cpu' and backend == 'cpu' or kind == 'gpu' and backend == 'gpu' or kind == 'fgs' and backend == 'gpu' and precond == 'mcfgs')


def solver_path(root, backend):
    r = Path(root).expanduser().resolve()
    if backend == 'cpu':
        for q in ('RUN_GENERALIZED_CPU.py', 'generalized_cpu/named_mesh.py'):
            if not (r/q).is_file():
                raise ValueError(f'CPU solver file missing: {r/q}')
    elif backend == 'gpu':
        for q in ('wall_sst/run_wall_sst.py', 'wall_sst/named_mesh.py', 'wall_sst/generalized_patches.py', 'wall_sst/build_support.py'):
            if not (r/q).is_file():
                raise ValueError(f'Named-boundary GPU solver file missing: {r/q}. Use experimental/nodals-lite-generalized, not the older centroid-only installation.')
        if "if 'boundaries' in c:" not in (r/'wall_sst/run_wall_sst.py').read_text():
            raise ValueError('This GPU runner does not implement named boundary cases.')
    else:
        raise ValueError('Unknown backend')
    return r


def case_options(c, settings):
    model = settings['model']; backend = settings.get('backend', 'cpu')
    if not supported(backend, model):
        raise ValueError('CPU supports laminar/k-tau; GPU supports k-tau/k-omega SST.')
    if backend == 'gpu':
        if any(b['type']=='pressure_outlet' and b['pressure_Pa'] != 0 for b in c['boundaries'].values()):
            raise ValueError('The named GPU runner currently requires zero prescribed outlet pressure.')
        # Do not copy CPU split-kernel flags into the fused native GPU route.
        c.update(backend='gpu', turbulence_model=model, wall_profile='fused', scalar_execution='mixed',
                 amg_backend='pmis', amg_smoother='l1jacobi', amg_refresh_fine=True,
                 amg_terminal=128, amg_sweeps=1, cf_theta=.25, cf_pmax=8, amg_jacobi_omega=.7,
                 bf3_lowrank=True, fixed_run_outputs=True, inlet_omega=1/c['inlet_tau'])
        c.pop('pressure_cache_p1', None); c.pop('pressure_cache_p2', None)
    smoother=settings.get('amg_smoother','l1jacobi')
    if smoother not in (('jacobi','l1jacobi','mcgs') if backend=='gpu' else ('jacobi','l1jacobi')):raise ValueError('Invalid AMG smoother for selected backend')
    c['amg_smoother']=smoother
    precond = settings.get('scalar_preconditioner', 'jacobi')
    if backend=='gpu':
        if precond not in ('jacobi', 'mcfgs'): raise ValueError('Invalid scalar preconditioner')
        c['scalar_preconditioner']=precond
    for key,title,default,kind,scope in CONTROLS:
        if key not in settings or not active(scope,backend,model,c['wall_sampling'],precond): continue
        if kind=='int':
            value=int(settings[key]);
            if value<1: raise ValueError(title+' must be an integer >= 1')
            if key=='scalar_fgs_sweeps' and value>8: raise ValueError('Scalar MCFGS sweeps must be 1–8')
            if key=='adaptive_threads' and value>256: raise ValueError('Adaptive threads must be <=256')
        else:
            value=preprocess.positive(settings[key],title)
            if value>1: raise ValueError(title+' must be <= 1')
        c[key]=value
    c['archive_checkpoints']=bool(settings.get('archive_checkpoints',False))
    return c


def cooperative_support(root,cfg):
    root=Path(root)
    if cfg.get('backend')=='gpu':p=root/'wall_sst'/('run_a9_omega.py' if cfg.get('turbulence_model')=='komega_sst' else 'run_a4_adaptive.py')
    else:p=root/('RUN_GENERALIZED_CPU_LAMINAR.py' if cfg.get('flow_model')=='laminar' else 'RUN_GENERALIZED_CPU_FLOW.py')
    marker='# LITESOLVE_GUIDED_STOP_V1' if cfg.get('flow_model')=='laminar' else '# LITESOLVE_RANS_STOP_V1'
    return p.is_file() and marker in p.read_text(encoding='utf-8')
