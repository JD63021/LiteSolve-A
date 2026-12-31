# SPDX-License-Identifier: GPL-3.0-or-later
"""Discover mesh inputs from completed LiteSolve-A runs. Never load solver fields here."""
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile
import math, re, datetime
from . import dfg3d_mesh, pipe_500d as vm
from .unified_benchmark import (RANS_BENCHMARKS, PIPE_ID, SUDO_ID, CHOI_ID, AHMED_ID,
                                STEP_ID, SLIP_ID, CYLINDER_ID)
from .unified_core import read

HERE=Path(__file__).resolve().parent
BUNDLE=HERE/'mesh_defaults'
CHANNELS={PIPE_ID:'cylinder', vm.ID:'cylinder', SUDO_ID:'sudo90', CHOI_ID:'choi180', AHMED_ID:'ahmed25',
          STEP_ID:'ve_step', SLIP_ID:'ve_step'}
# The earlier coarse case is only a fallback when the selected run is unavailable.
FALLBACK=dfg3d_mesh.settings(dict(method='gmsh',sectors=64,span=32,h=.020))
TARGET={'cd':6.01929929,'cl':.0100494362,'dp':.169749437}
TOL={'cd':6.e-8,'cl':6.e-9,'dp':6.e-8}
ERRORS=(KeyError,TypeError,ValueError,OSError,OverflowError,AttributeError,IndexError,BadZipFile,EOFError)

@dataclass
class Preset:
    key:str
    data:dict
    tets:int
    project:Path=None
    run:Path=None
    when:str=''
    status:str='bundled'
    prepared:Path=None

    @property
    def raw(self):
        if self.project is None:return None
        path=self.project/'raw.npz'
        return path if path.is_file() else None

    def label(self):
        kind='Ahmed A8' if self.data.get('ahmed_archive') else ('Structured' if self.data.get('structured') else 'Gmsh')
        return '   •   '.join(v for v in (kind,f'{self.tets:,} tets' if self.tets else '',self.when,self.status) if v)

def roots(extra=()):
    home=Path.home()
    paths=[*extra,home/'Downloads/LiteSolve-A_Unified_results',home/'Downloads/LiteSolve-A_projects',
           home/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite/results_unified']
    return list(dict.fromkeys(Path(p).expanduser().resolve() for p in paths if p and str(p).strip() and Path(p).expanduser().is_dir()))

def selected_result(r):
    return (r.get('converged') is True and int(r.get('steps',r.get('it',0)))==224
            and all(abs(float(r[k])-v)<=TOL[k] for k,v in TARGET.items()))

def cylinder_settings(raw):
    c=dfg3d_mesh.settings(raw)
    if c['method']!='gmsh':raise ValueError('Expected a Gmsh volume mesh.')
    return c

def _number(value):
    n=float(value)
    if not math.isfinite(n) or n<0:raise ValueError('Invalid mesh parameter')
    return int(n) if n.is_integer() else n

def clean_request(key,req):
    """Only mesher controls go into distributable presets. Omit paths and case settings."""
    if key==CYLINDER_ID:return cylinder_settings(req)
    if key==AHMED_ID and req.get('ahmed_archive') and req['source']=='import':
        return dict(source='import',ahmed_archive=True,cap=1500000)
    if req['source']!=CHANNELS[key]:raise ValueError('Different geometry')
    if key in (SLIP_ID,STEP_ID) and req.get('step_id',STEP_ID)!=key:raise ValueError('Different step width')
    s=bool(req.get('structured',False))
    d=dict(source=req['source'],structured=s,cap=_number(req['cap']))
    if key in (SLIP_ID,STEP_ID):d['step_id']=key
    if key in (PIPE_ID,vm.ID,SUDO_ID,CHOI_ID):d['diameter']=_number(req['diameter'])
    if key==vm.ID:
        vm.check_request(req)
        d['length']=vm.L
    if s:
        if key in (STEP_ID,SLIP_ID):
            fields=['floor_first','wall_first','up','near','tail','lower','upper','span']
            if key==SLIP_ID:
                req=dict(req,step_first=req.get('step_first',.1*.0381))
                fields.append('step_first')
        else:
            fields=['first','growth','axial']
            if key!=CHOI_ID:fields.append('sectors')
        d.update({k:_number(req[k]) for k in fields})
    else:
        if key==CHOI_ID:raise ValueError('Choi requires a structured mesh.')
        d.update({k:_number(req[k]) for k in ('h','mesh_threads','layer_smoothing')})
        d['local']={};d['layers']={}
        if not req['local'] or set(req['local'])!=set(req['layers']):raise ValueError('Missing local face controls')
        for tag,h in req['local'].items():
            if not re.fullmatch(r'[0-9]+',tag):raise ValueError('Expected numeric CAD face IDs')
            d['local'][tag]=_number(h)
            v=req['layers'][tag]
            layer={'enabled':bool(v['enabled'])}
            for name in ('first','layers','ratio'):
                layer[name]=_number(v[name]) if str(v[name]).strip() else ''
            d['layers'][tag]=layer
        box=req.get('box')
        d['box']=None
        if box:
            if any(len(box[k])!=3 for k in ('lo','hi')):raise ValueError('Invalid box')
            d['box']=dict(lo=list(map(float,box['lo'])),hi=list(map(float,box['hi'])),h=_number(box['h']))
        if key==AHMED_ID:d['ahmed_sizes']={k:_number(req['ahmed_sizes'][k]) for k in ('body','gap','wake')}
    return d

def _stamp(run):
    tokens=re.findall(r'(?<!\d)(\d{8}_\d{6})(?:_(\d{1,6}))?',run.name)
    if tokens:
        try:return datetime.datetime.strptime('_'.join([tokens[-1][0],tokens[-1][1] or '0']),'%Y%m%d_%H%M%S_%f')
        except ValueError:pass
    return datetime.datetime.fromtimestamp((run/'case.json').stat().st_mtime)

def _candidates(root):
    if (root/'case.json').is_file():yield root
    for pattern in ('DFG_3D1Z_*/run_3d1z_*/case.json','project_*/runs/*/case.json',
                    'runs/*/case.json','*/case.json'):
        for f in root.glob(pattern):
            if f.is_file():yield f.parent

def _project(run,c):
    if run.parent.name=='runs':return run.parent.parent
    if (run.parent/'mesh_report.json').is_file():return run.parent
    return Path(c.get('mesh','')).expanduser().parent

def _settings(proj,key,b,c):
    prepared=proj/Path(c.get('mesh','')).name
    frozen=prepared.with_suffix('.mesh.json')
    if key==AHMED_ID and b.get('mesh_method')=='archived_A8':
        req=dict(source='import',ahmed_archive=True)
    elif frozen.is_file():
        req=read(frozen)
    else:
        p=proj/'mesh_request.json'
        req=read(p)
        # A project can be remeshed while earlier prepared meshes remain intact.
        if prepared.is_file() and p.stat().st_mtime>prepared.stat().st_mtime+1:
            raise ValueError('Project mesh was changed after preparation.')
    if (key in (STEP_ID,SLIP_ID) and 'structured' in b and
        bool(req.get('structured'))!=bool(b['structured'])):raise ValueError('Mesh method changed')
    if key in (PIPE_ID,vm.ID,SUDO_ID,CHOI_ID) and 'diameter_m' in b and not math.isclose(float(b['diameter_m']),float(req['diameter'])):
        raise ValueError('Dimension changed')
    return clean_request(key,req),prepared if prepared.is_file() else None

def discover(search,keys=None):
    """Prefer the most recent saved solution by run start, including iteration-limited runs."""
    wanted=set(keys or [CYLINDER_ID,*RANS_BENCHMARKS])
    found={};skipped=[]
    candidates=set()
    for root in search:
        candidates.update(_candidates(Path(root)))
    for run in sorted(candidates,key=lambda x:(_stamp(x),str(x)),reverse=True):
        try:
            c=read(run/'case.json')
            b=c.get('benchmark_spec',{})
            key=b.get('id')
            if key not in wanted or key in found:continue
            proj=_project(run,c)
            final=run/'result.json'
            if final.is_file():
                r=read(final)
                if str(r.get('status','')).upper().startswith(('FAIL','ERROR','DIVERG')):continue
                status='converged' if r.get('converged') else 'finished, convergence unconfirmed'
            elif key!=CYLINDER_ID and (run/'checkpoint.npz').is_file() and (run/'history.json').is_file():
                r={}
                status='checkpoint only'
            else:continue
            when=_stamp(run)
            if key==CYLINDER_ID:
                if not selected_result(r):continue
                req=cylinder_settings(b['settings'])
                prepared=None
            else:
                if c.get('flow_model','rans')!='rans':continue
                req,prepared=_settings(proj,key,b,c)
            rep=read(proj/'mesh_report.json') if (proj/'mesh_report.json').is_file() else {}
            tets=int(r.get('tets') or rep.get('tets') or 0)
            if tets<=0:raise ValueError('Missing mesh count.')
            if rep and rep['tets']!=tets:
                # Only a versioned request can describe an older, replaced project mesh.
                if not prepared or not prepared.with_suffix('.mesh.json').is_file():
                    raise ValueError('Mesh report no longer matches this run')
            if key==CYLINDER_ID and rep and cylinder_settings(rep['settings'])!=req:
                raise ValueError('Different Gmsh settings')
            found[key]=Preset(key,req,tets,proj,run,when.strftime('%Y-%m-%d %H:%M:%S'),status,prepared)
            if set(found)==wanted:break
        except ERRORS as e:skipped.append((run,str(e)))
    return found,skipped

def bundled():
    path=BUNDLE/'presets.json'
    if not path.is_file():return {}
    d=read(path)
    entries={}
    for key,row in d.items():
        if key not in CHANNELS and key!=CYLINDER_ID:continue
        entry=Preset(key,clean_request(key,row['mesh']),int(row['tets']))
        directory=BUNDLE/key
        if (directory/'raw.npz').is_file():entry.project=directory
        entries[key]=entry
    return entries

def options(key,paths):
    local,_=discover(roots(paths),[key])
    saved=bundled()
    return [v for v in (local.get(key),saved.get(key)) if v]


def check_raw(p):
    """Validate the volume against the mesh actually used for the selected run."""
    import numpy as np
    if not p.raw:return False
    try:
        report=read(p.project/'mesh_report.json')
        if report['tets']!=p.tets:return False
        if p.key==CYLINDER_ID:
            if cylinder_settings(report['settings'])!=p.data:return False
            original=p.run/'mesh.npz' if p.run else None
        else:
            if clean_request(p.key,read(p.project/'mesh_request.json'))!=p.data:return False
            original=p.prepared
        with np.load(p.raw,allow_pickle=False) as raw:
            e=raw['E']
            if len(e)!=p.tets or set(raw.files)!={'X','E',*('face_'+k for k in report['faces'])}:return False
            if original and original.is_file():
                with np.load(original,allow_pickle=False) as solved:
                    if not np.array_equal(raw['X'],solved['X']):return False
                    other=solved['E']
                    if e.shape!=other.shape:return False
                    for a in range(0,len(e),65536):
                        sl=slice(a,a+65536)
                        if not np.array_equal(np.sort(e[sl],axis=1),np.sort(other[sl],axis=1)):return False
            elif p.run and p.key!=CYLINDER_ID:return False
        return True
    except ERRORS:return False


def cylinder_default(paths):
    # Prefer the specified 224-step case, never whichever mesh happened to run last.
    matches=options(CYLINDER_ID,paths)
    for entry in matches:
        if entry.raw and check_raw(entry):return entry,True
    return (matches[0],False) if matches else (None,False)


def copy_cylinder(entry,dst):
    import shutil
    if not entry.raw:raise ValueError('The selected mesh is no longer available.')
    for name in ['raw.npz','mesh_report.json','preview.npz','mesh.vtu']:
        src=entry.project/name
        if src.is_file():shutil.copyfile(src,dst/name)
