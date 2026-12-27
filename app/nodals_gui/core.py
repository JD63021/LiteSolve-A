"""File/process contract with NodalS; no Qt or solver imports."""
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def resolve(root, value):
    return (Path(root)/Path(value).expanduser()).resolve()


def validate(root, case):
    root=Path(root).expanduser().resolve(); case=Path(case).expanduser().resolve()
    from .backend_controls import solver_path, supported
    cfg=read_json(case)
    backend=cfg.get('backend');model=cfg.get('flow_model',cfg.get('turbulence_model','ktau_sst'))
    if backend=='gpu': solver_path(root,backend)
    elif not (root/'RUN_GENERALIZED_CPU.py').is_file(): raise ValueError('Select the NodalS generalized CPU directory.')
    if not cfg.get('boundaries') or not supported(backend,model):
        raise ValueError('Select a supported named-boundary CPU or GPU case.')
    if backend=='gpu' and any(b['type']=='pressure_outlet' and b.get('pressure_Pa',0)!=0 for b in cfg['boundaries'].values()):
        raise ValueError('GPU outlet traction must be zero.')
    if not resolve(root,cfg['mesh']).is_file(): raise ValueError('Mesh file not found: '+str(resolve(root,cfg['mesh'])))
    if not str(cfg.get('output','')).strip(): raise ValueError('Case output prefix is required.')
    t=cfg.get('cpu_threads')
    if type(t) is not int or not 1<=t<=256: raise ValueError('cpu_threads must be an integer from 1 to 256.')
    return cfg


def command(root, interpreter, case):
    root=Path(root).expanduser().resolve();case=Path(case).expanduser().resolve()
    cfg=validate(root,case)
    if not interpreter.strip():raise ValueError('Set the solver Python executable.')
    return interpreter.strip(), ['-u',str(root/('wall_sst/run_wall_sst.py' if cfg['backend']=='gpu' else 'RUN_GENERALIZED_CPU.py')),str(case),'--no-monitor']


def output_run(line,root,cfg):
    if not line.startswith('OUTPUT '): return None
    path=resolve(root,line[7:].strip());prefix=resolve(root,cfg['output'])
    if path.parent!=prefix.parent or not path.name.startswith(prefix.name+'_'):
        raise ValueError('Unexpected solver output directory: '+str(path))
    return path


def history(run):
    try:
        rows=read_json(Path(run)/'history.json')
        return [r for r in rows if isinstance(r,dict)] if isinstance(rows,list) else []
    except (OSError,ValueError):return []


def outcome(run, code):
    try: r=read_json(Path(run)/'result.json') if run else {}
    except (OSError,ValueError):r={}
    if code==0 and r.get('converged') is True:return 'Converged'
    if code in (0,3) and r.get('converged') is False:return 'Finished — not converged'
    return f'Failed / incomplete (exit {code})'


def latest_vtu(run):
    files=list((Path(run)/'vtu').glob('*.vtu'))
    return max(files,key=lambda p:(p.stat().st_mtime_ns,p.name)) if files else None


def series(rows, density=1.):
    """Named curve groups; sparse reports stay sparse, never zero-filled."""
    groups={k:{} for k in ('Residuals','Pressure [Pa]','Flow [m³/s]','Wall force [N]','Wall shear [Pa]','Centroid y+','Flux error [%]','Cycle time [s]')}
    def add(group,label,it,value):
        try:x,y=float(it),float(value)
        except (TypeError,ValueError):return
        if math.isfinite(x) and math.isfinite(y):groups[group].setdefault(label,[]).append((x,y))
    for r in rows:
        it=r.get('it')
        for k,label in [('nonlinear_mom','Momentum'),('nonlinear_cont','Continuity'),('k_true_rtol','k (linear)'),('tau_true_rtol','ω (linear)' if r.get('turbulence_model')=='komega_sst' else 'τ (linear)'),('pressure_true_rtol','Pressure (linear)')]:add('Residuals',label,it,r.get(k))
        if isinstance(r.get('dp'),(int,float)):add('Pressure [Pa]','Overall ΔP',it,density*r['dp'])
        for name,d in r.get('ports',{}).items():
            add('Pressure [Pa]',name,it,d.get('pressure_Pa'));add('Flow [m³/s]',name,it,d.get('flow_m3_s'))
        for name,d in r.get('wall_patches',{}).items():
            v=d.get('reaction_plus_shear_N',d.get('direct_plus_shear_N',[]))
            for axis,y in zip('xyz',v):add('Wall force [N]',name+' F'+axis,it,y)
            add('Wall shear [Pa]',name,it,d.get('mean_wall_shear_Pa'));add('Centroid y+',name,it,d.get('centroid_yplus_mean'))
        add('Centroid y+','Overall',it,r.get('yp'))
        add('Flux error [%]','Outlet vs inlet',it,r.get('outlet_flux_error_pct'))
        add('Cycle time [s]','Production',it,r.get('production_seconds',r.get('cycle_s')))
    return groups


def plot(fig,rows,density=1.,patch=None):
    fig.clear();axes=fig.subplots(4,2).ravel()
    for ax,(group,curves) in zip(axes,series(rows,density).items()):
        ax.set_title(group,fontsize=13);ax.set_xlabel('Outer iteration',fontsize=11);ax.grid(alpha=.25);ax.tick_params(labelsize=10)
        if group=='Residuals':ax.set_yscale('log')
        for name,xy in curves.items():
            if patch and group in ('Wall force [N]','Wall shear [Pa]','Centroid y+') and not (name==patch or name.startswith(patch+' F')):continue
            if group=='Residuals':xy=[(x,y) for x,y in xy if y>0]
            if xy:
                x,y=zip(*xy);ax.plot(x,y,label=name,linewidth=1.2)
        if ax.lines:ax.legend(fontsize=10,loc='best')
        else:ax.text(.5,.5,'Not recorded yet',ha='center',va='center',transform=ax.transAxes,fontsize=11)
    fig.tight_layout(pad=1.1)
