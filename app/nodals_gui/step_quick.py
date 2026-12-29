# SPDX-License-Identifier: GPL-3.0-or-later
"""Create a fresh 3H slip-side project through the regular LiteSolve-A mesh and case workers."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from . import step_mesh as grid
from . import unified_step as step
from .unified_core import read, write
from perf13 import runner

BASE=Path(__file__).resolve().parents[2]


def mesher_python(explicit):
    if explicit:
        return explicit
    for python in (os.environ.get('LITESOLVE_MESHER_PYTHON'), os.environ.get('LITESOLVE_GUI_PYTHON'),
                   str(Path.home()/'litesolve-gui-venv/bin/python'),sys.executable,'python3'):
        if not python:
            continue
        try:
            if subprocess.run([python,'-c','import numpy, scipy, gmsh'],stderr=subprocess.DEVNULL).returncode==0:
                return python
        except OSError:
            pass
    raise ValueError('Set --mesher-python to the Python executable containing Gmsh.')


def prepare(args):
    solver=args.solver_root.expanduser().resolve()
    if not (solver/'run_unified.py').is_file():
        raise ValueError('Pass --solver-root pointing to the existing NodalS nodals_lite folder.')
    structured=args.mesh!='gmsh'
    if args.no_layers and structured:
        raise ValueError('--no-layers applies to --mesh gmsh only.')
    py=sys.executable if structured else mesher_python(args.mesher_python)
    out=args.output_root.expanduser().resolve()/('project_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print('PROJECT',out,flush=True)
    req=dict(source='ve_step',step_id=step.SLIP_ID,structured=structured,solver_root=str(solver),cap=5000000)
    def worker(phase,values):
        request=out/('geometry_request.json' if phase=='scan' else 'mesh_request.json')
        write(request,values)
        subprocess.run([py,'-u','-m','nodals_gui.unified_mesh',phase,str(request)],check=True)
    worker('scan',req)
    faces=read(out/'geometry.json')['faces']
    groups={f['id']:f['label'] for f in faces}
    if structured:
        req.update(grid.SLIP_COARSE if args.mesh=='coarse' else grid.SLIP_DEFAULT)
    else:
        advice=step.guidance(step.SPEED,step.NU,40)
        req.update(h=.01143,mesh_threads=min(64,args.threads),layer_smoothing=6,local={},layers={})
        for f in faces:
            if f['suggested']!='wall':
                continue
            floor=f['label']=='floor'
            if floor:req['local'][f['id']]=.00762
            req['layers'][f['id']]=dict(enabled=not args.no_layers, layers=1,ratio=1.2,
                    first=advice['floor' if floor else 'other']['first'])
    worker('mesh',req)
    settings=dict(step.SLIP_SETTINGS,physics='rans',scheme='steady',wall='bf3',backend='gpu',
                  mode='perf13_simple',density=1.225,nu=step.NU,threads=args.threads,gpu=args.gpu,
                  outer=args.outer)
    conditions={k:dict(type=v,speed=step.SPEED,k=step.K_IN,omega=step.OMEGA_IN,pressure=0.)
                for k,v in grid.kinds(step.SLIP_ID).items()}
    write(out/'prepare.json',dict(assignments=groups,conditions=conditions,settings=settings,
          benchmark_spec=step.spec(structured,'slip',args.profile,step.SLIP_ID)))
    subprocess.run([sys.executable,'-u','-m','nodals_gui.unified_bridge',str(solver),str(out)],check=True)
    return out


def monitor(out):
    subprocess.Popen(['bash',str(BASE/'LiteSolve-A_Live.sh'),str(out)],start_new_session=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',choices=('structured','coarse','gmsh'),default='structured')
    p.add_argument('--no-layers',action='store_true',help='Use Gmsh without wall layers')
    p.add_argument('--profile',choices=('plug','fitted'),default='plug')
    p.add_argument('--solver-root',type=Path,default=Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite')
    p.add_argument('--output-root',type=Path,default=Path.home()/'Downloads/LiteSolve-A_Unified_results')
    p.add_argument('--mesher-python')
    p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--outer',type=int,default=step.SLIP_SETTINGS['outer'])
    p.add_argument('--check',action='store_true',help='Generate and verify the case without CUDA')
    p.add_argument('--live',action='store_true',help='Open the convergence and benchmark window for this run')
    a=p.parse_args()
    if a.outer<4 or a.gpu<0 or not 1<=a.threads<=256:
        p.error('Use at least 4 iterations, a nonnegative GPU index and 1 to 256 threads.')
    project=prepare(a)
    cmd=[str(project),'--gpu',str(a.gpu),'--threads',str(a.threads)]
    if a.check:cmd.append('--check')
    return runner.main(cmd,on_output=monitor if a.live else None)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        sys.exit('3H step stopped. '+str(exc))
