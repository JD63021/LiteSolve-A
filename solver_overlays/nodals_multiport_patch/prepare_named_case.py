#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a named Gmsh P1 tetrahedral fluid mesh using an editable unified case template."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'generalized_cpu'))
from unified.ports_normal import install
from unified.multiport import topology
from generalized_patches import Ports
install(Ports)
from named_mesh import build_mesh,read_gmsh

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mesh',type=Path,required=True);p.add_argument('--case',type=Path,required=True,help='JSON case containing exact physical surface names and boundary types');p.add_argument('--output',type=Path,required=True,help='New editable .case path');p.add_argument('--scale',type=float,default=1.,help='Convert mesh coordinates to metres (0.001 for mm)');p.add_argument('--force',action='store_true');a=p.parse_args()
    if a.output.suffix!='.case':p.error('--output must end in .case')
    out=a.output.resolve();npz=out.with_suffix('.npz');cfg=json.loads(a.case.read_text());kind=cfg.get('flow_model')
    if kind not in ('laminar','rans'):p.error('Template must select laminar or rans')
    if kind=='rans' and (cfg.get('time_scheme','steady')!='steady' or cfg.get('wall_sampling')!='centroid'):p.error('Initial RANS named cases support steady centroid wall functions only')
    if not a.force and (out.exists() or npz.exists()):p.error('Output exists; use a new name or explicitly specify --force')
    X,E,patches=read_gmsh(a.mesh);topology(E)
    m=build_mesh(X,E,patches,cfg,scale=a.scale);topology(m['E'])
    cfg.pop('reference',None);cfg.pop('restart_checkpoint',None);cfg.pop('potential_initial_file',None);cfg.pop('inlet_speed',None)
    cfg.update(mesh=str(npz),output=str(ROOT/'results_unified'/out.stem),initialization='mesh',pipe50_diagnostics=False)
    if kind=='rans':
        inlet=next(b for b in cfg['boundaries'].values() if b['type']=='velocity_inlet');cfg.update(inlet_k=float(inlet['k']),inlet_tau=1/float(inlet['omega']))
    out.parent.mkdir(parents=True,exist_ok=True);np.savez(npz,**m);out.write_text(json.dumps(cfg,indent=2)+'\n');print('CASE',out,'MESH',npz,'nodes',len(m['X']),'tets',len(m['E']),'patches',list(cfg['boundaries']))
if __name__=='__main__':main()
