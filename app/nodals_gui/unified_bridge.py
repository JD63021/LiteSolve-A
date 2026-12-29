# SPDX-License-Identifier: GPL-3.0-or-later
"""Executed in the solver Python environment, with its actual named mesh importer."""
import argparse,sys,time
from pathlib import Path
import numpy as np
from .unified_core import read,write,load_npz,audit_mesh,configure,group_faces
from .unified_surface import face_snapshot,validate_original,group_arrays,PREFIX

def pressure_factor(value):
    try:
        number=float(value)
    except (ValueError,TypeError,OverflowError):
        number=0.
    if isinstance(value,bool) or not 0. < number <= 1.:
        raise ValueError('Pressure relaxation must be greater than 0 and at most 1.')
    return number

def prepare(root,project):
    root=Path(root).resolve();project=Path(project).resolve();req=read(project/'prepare.json');s=req['settings']
    mpi=s.get('mode')=='mpi_simple'
    general=s.get('case_kind')=='general_rans'
    if general and ('benchmark_spec' in req or not s.get('bundled_rans') or
                    s.get('mode') not in ('mpi_simple','perf13_simple','resident_simple','resident_coupled')):
        raise ValueError('Select a bundled RANS solver for a custom case.')
    bundled=general or mpi or (s.get('bundled_rans') and s.get('mode') in ('perf13_simple','resident_simple','resident_coupled') and 'benchmark_spec' in req)
    if bundled:
        from cpu_mpi.benchmark_mesh import build_mesh
        base={}
    else:
        if not (root/'run_unified.py').exists():raise RuntimeError('Select the installed NodalS_UNIFIED_STAGE1/turbulence/nodals_lite directory')
        sys.path[:0]=[str(root),str(root/'generalized_cpu')]
        from generalized_patches import Ports
        from unified.ports_normal import install
        install(Ports)
        from named_mesh import build_mesh
        from unified.multiport import topology
        # Base settings from the actual frozen solver template, not a reimplementation.
        base=read(root/'cases_unified'/('rans_pipe.case' if s['physics']=='rans' else 'laminar_pipe.case'))
    X,E,faces=load_npz(project/'raw.npz')
    outward={} if general else None
    E,faces,audit=audit_mesh(X,E,faces,outward_vectors=outward)
    groups,bcs=group_faces(faces,req['assignments'],req['conditions'],s['physics'])
    mesh_path=project/f'mesh_prepared_{time.time_ns()}.npz'
    cfg=configure(base,s,bcs,mesh_path,project/'runs'/'solution')
    report=dict(audit=audit,groups={k:len(v) for k,v in groups.items()},conditions=bcs)
    if general:
        from .general_rans import prepare_ports
        m,report['inlets']=prepare_ports(X,E,groups,cfg,req['assignments'],outward)
    elif bundled:
        m=build_mesh(X,E,groups,cfg,req.get('benchmark_spec',{}))
    else:
        m=build_mesh(X,E,groups,cfg)
        topology(m['E'])
    snapshot=face_snapshot(X,E,faces,req['assignments'],m)
    validate_original({k[len(PREFIX):]:v for k,v in snapshot.items() if k.startswith(PREFIX)},req['assignments'],group_arrays(m,cfg));m.update(snapshot)
    # Keep validated pipe diagnostics only for untouched benchmark geometry and matching ports.
    meta=read(project/'geometry.json')
    if not bundled and meta.get('source')=='benchmark' and meta.get('benchmark')==s['physics'] and meta.get('reference') and set(groups)=={f['id'] for f in meta['faces']} and all(k==v for k,v in req['assignments'].items()):
        ref=dict(meta['reference']);ref['Ub']=next(b['speed_m_s'] for b in bcs.values() if b['type']=='velocity_inlet');ref['Re']=ref['Ub']*ref['D']/cfg['nu'];cfg['reference']=ref
        source=read(root/'cases_unified'/f"{meta['benchmark']}_pipe.case")
        with np.load(root/Path(source['mesh']),allow_pickle=False) as raw:
            if np.array_equal(raw['X'],m['X']):
                for k in ('section_nodes','section_tri','section_area','section_s','axis','diameter'):
                    if k in raw:m[k]=raw[k]
    if 'benchmark_spec' in req:
        from .unified_benchmark import attach_case
        attach_case(cfg,m,req['benchmark_spec'])
    # The 3H step also has a preset. An explicit value takes priority over it.
    if bundled and 'pressure_relaxation' in s:
        cfg['pressure_relaxation']=pressure_factor(s['pressure_relaxation'])
    tmp=mesh_path.with_suffix('.tmp.npz');np.savez(tmp,**m);tmp.replace(mesh_path);write(project/'model.case',cfg)
    from .solver_adapter import write_mesh_vtu
    write_mesh_vtu(project/'mesh.vtu',m['X'],m['E']);write(project/'boundary_report.json',report)
    if s['physics']=='rans' and 'benchmark_spec' in req and (project/'mesh_request.json').is_file():
        # Keep the controls paired with this version of the prepared mesh.
        write(mesh_path.with_suffix('.mesh.json'),read(project/'mesh_request.json'))
    print('CASE_READY',project/'model.case',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('project');a=p.parse_args();prepare(a.root,a.project)
