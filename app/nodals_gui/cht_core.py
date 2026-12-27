"""Adapter for the existing Spherex T10A/T10B advective backend, no solver changes."""
import json
import math
from pathlib import Path
from datetime import datetime
from .core import read_json, resolve

REGIONS=('hot','cold','solid')

def existing(path):
    p=Path(path).expanduser().resolve()
    if not p.is_file(): raise ValueError('File not found: '+str(p))
    return p

def solver(root,script):
    root=Path(root).expanduser().resolve();return root,existing(root/script)

def flow_config(root,cfg,steps,project):
    c=json.loads(json.dumps(cfg));root=Path(root).expanduser().resolve()
    if set(steps)!=set(REGIONS):raise ValueError('Three STEP regions required')
    c['step_files']={k:str(existing(steps[k])) for k in REGIONS}
    for k in REGIONS:
        if Path(c['step_files'][k]).suffix.lower() not in ('.step','.stp'):raise ValueError('Select a STEP file for '+k)
    if len(set(c['step_files'].values()))!=3:raise ValueError('Use three separate fluid/solid STEP files')
    lo,hi=float(c['hmin_mm']),float(c['hmax_mm'])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0<lo<=hi):raise ValueError('Invalid mesh sizes in mm')
    c['flow_template']=str(existing(resolve(root,c['flow_template'])))
    for n in REGIONS[:2]:
        if c[n]['inlet_port'] not in ('side','axial'):raise ValueError('Spherex inlet_port must be side or axial')
        for k in ('Re','nu','density'):
            if not math.isfinite(float(c[n][k])) or float(c[n][k])<=0:raise ValueError('Invalid '+n+'.'+k)
    if c.get('parallel_flow') and str(c['hot']['gpu'])==str(c['cold']['gpu']):raise ValueError('Parallel flow requires distinct GPU IDs; use sequential single GPU instead')
    c['live_monitor']=False;c['output']=str(Path(project).resolve()/'spherex_flow')
    return c

def validate_flow_run(run):
    run=Path(run).expanduser().resolve()
    for n in REGIONS:existing(run/(n+'.npz'))
    existing(run/'mesh_audit.json');existing(run/'case.json')
    return run

def thermal_config(cfg,run,project):
    c=json.loads(json.dumps(cfg));run=validate_flow_run(run);base=read_json(run/'case.json')
    for n in REGIONS[:2]:
        existing(run/(n+'.case'))
        fc=read_json(run/(n+'.case'))
        if fc.get('wall_sampling')!='centroid' or fc.get('turbulence_model')!='ktau_sst' or not fc.get('bf3'):raise ValueError('CHT backend requires centroid BF3 k-tau frozen flow')
        for k in ('nu','density','Re','inlet_port'):
            if k in c[n] and c[n][k]!=base[n][k]:raise ValueError('Frozen flow property changed: '+n+'.'+k)
        for k in ('inlet_temperature_K','cp','Pr','Prt'):
            if not math.isfinite(float(c[n][k])) or float(c[n][k])<=0:raise ValueError('Invalid thermal property '+n+'.'+k)
    if c['hot']['inlet_temperature_K']<=c['cold']['inlet_temperature_K']:raise ValueError('Hot inlet must exceed cold')
    if c.get('thermal_convection_form','advective')!='advective':raise ValueError('Select the advective thermal case')
    if c.get('thermal_backend')!='gpu':raise ValueError('This workspace selects the GPU thermal backend')
    if int(c['thermal_updates'])<1:raise ValueError('Positive thermal_updates required')
    c['output']=str(Path(project).resolve()/'spherex_thermal');c['save_vtu']=True
    return c

def thermal_args(root,case,run,hot,cold,hot_min,cold_min):
    root,script=solver(root,'THERMAL_SPHEREX_ADVECTIVE.py');run=validate_flow_run(run)
    return ['-u',str(script),str(existing(case)),'--run',str(run),'--hot-checkpoint',str(existing(hot)),'--cold-checkpoint',str(existing(cold)),'--hot-min',str(int(hot_min)),'--cold-min',str(int(cold_min))]

def output_path(line,prefix):
    if not line.startswith('OUTPUT '):return None
    p=Path(line[7:].split(' FLOW RUN ',1)[0].strip()).resolve();q=Path(prefix).resolve()
    if p.parent!=q.parent or not p.name.startswith(q.name+'_'):raise ValueError('Unexpected CHT output: '+str(p))
    return p

def new_project(base=None):
    import tempfile
    p=Path(base or Path.home()/'NodalS_projects'/'CHT');p.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=p))

def save_case(path,cfg):
    Path(path).write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n');return Path(path)

def plot(fig,rows):
    fig.clear();axes=fig.subplots(2,2).ravel()
    for ax,(title,fields,log) in zip(axes,[('Thermal algebraic residual',[('global_rel','Global'),('inner_rel','Linear')],True),('Heat duty [W]',[('hot_W','Hot → solid'),('cold_W','Solid → cold')],False),('Outlet temperature [K]',[('hot_Tout','Hot'),('cold_Tout','Cold')],False),('Solid energy mismatch [%]',[('solid_energy_pct','Solid')],False)]):
        ax.set_title(title,fontsize=13);ax.set_xlabel('Thermal correction',fontsize=11);ax.tick_params(labelsize=10);ax.grid(alpha=.25)
        if log:ax.set_yscale('log')
        for k,label in fields:
            xy=[]
            for r in rows:
                try:x,y=float(r['update']),float(r[k])
                except (TypeError,ValueError,KeyError):continue
                if math.isfinite(x) and math.isfinite(y) and (not log or y>0):xy.append((x,y))
            if xy:ax.plot(*zip(*xy),label=label,marker='.')
        if ax.lines:ax.legend(fontsize=10)
        else:ax.text(.5,.5,'No data',ha='center',transform=ax.transAxes)
    fig.tight_layout()


def optional_json(path, default=None):
    try:return read_json(path)
    except (OSError,ValueError,TypeError):return default


def history_file(path):
    """Resolve an explicitly chosen JSON history, run directory or checkpoint."""
    if not str(path).strip():return None
    p=Path(path).expanduser().resolve()
    if p.is_file() and p.name=='history.json':return p
    if p.is_dir() and (p/'history.json').is_file():return p/'history.json'
    if p.suffix=='.npz':
        for q in (p.parent,p.parent.parent):
            if (q/'history.json').is_file():return q/'history.json'
    return None


def regional_history(run,name):
    if not run:return None
    run=Path(run).expanduser().resolve()
    paths=optional_json(run/'flow_runs.json')
    if isinstance(paths,list) and len(paths)==2:
        p=history_file(resolve(run,paths[REGIONS.index(name)]))
        if p:return p
    dirs=sorted(run.glob(name+'_flow_*'),reverse=True)
    for d in dirs:
        p=history_file(d)
        if p:return p
    return None


def history_rows(path,limit=None):
    rows=optional_json(path,[]) if path else []
    if not isinstance(rows,list):return []
    out=[]
    for r in rows:
        try:
            i=float(r['it'])
            if math.isfinite(i) and (limit is None or i<=limit):out.append(r)
        except (TypeError,ValueError,KeyError):continue
    return out


def saved_metadata(run):
    run=Path(run).expanduser().resolve()
    cfg=optional_json(run/'case.json',{}) or {};d=optional_json(run/'thermal_result.json',{}) or {}
    it=cfg.get('flow_iterations',{}) or {}
    for n in REGIONS[:2]:
        if n not in it:
            v=d.get('flow',{}).get(n,{}).get('checkpoint_it')
            if v is not None:it[n]=int(v)
    return cfg.get('source_run'),it


def thermal_rows(run):
    run=Path(run);rows=optional_json(run/'thermal_history.json')
    if isinstance(rows,list):return rows
    d=optional_json(run/'thermal_result.json',{}) or {}
    return d.get('history',[]) if isinstance(d.get('history'),list) else []


def plot_flow(fig,histories):
    fig.clear();axes=fig.subplots(2,3).ravel()
    def line(ax,rows,key,label,log=False):
        xy=[]
        for r in rows:
            try:x,y=float(r['it']),float(r[key])
            except (TypeError,ValueError,KeyError):continue
            if math.isfinite(x) and math.isfinite(y) and (not log or y>0):xy.append((x,y))
        if xy:ax.plot(*zip(*xy),label=label,linewidth=1.2)
    for ax,n in zip(axes[:2],REGIONS):
        ax.set_title(n.capitalize()+' fluid residuals',fontsize=13);ax.set_yscale('log')
        for k,label in [('nonlinear_mom','Momentum'),('nonlinear_cont','Continuity'),('pressure_true_rtol','Pressure (inner)'),('k_true_rtol','k (inner)'),('tau_true_rtol','tau (inner)')]:line(ax,histories.get(n,[]),k,label,True)
    for ax,(title,key) in zip(axes[2:],[('Pressure drop [m²/s²]','dp'),('Centroid y+','yp'),('Flux error [%]','outlet_flux_error_pct'),('Cycle time [s]','production_seconds')]):
        ax.set_title(title,fontsize=13)
        for n in REGIONS[:2]:line(ax,histories.get(n,[]),key,n.capitalize())
    for ax in axes:
        ax.set_xlabel('SIMPLE outer iteration',fontsize=11);ax.tick_params(labelsize=10);ax.grid(alpha=.25)
        if ax.lines:ax.legend(fontsize=10)
        else:ax.text(.5,.5,'No saved history',ha='center',transform=ax.transAxes)
    fig.tight_layout()
