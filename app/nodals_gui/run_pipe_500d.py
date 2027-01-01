# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the graded 500D pipe case, launch the packaged PERF13 solver, or read a run."""
import argparse
from datetime import datetime
from pathlib import Path

from . import symmetric_mesh, unified_benchmark as bm, pipe_500d as vm
from .unified_bridge import prepare
from .unified_core import DEFAULT, write, positive
from perf13 import runner


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',choices=['perf13','brp0','p2p1'],default='perf13')
    p.add_argument('--root',type=Path,default=Path.home()/'Downloads/LiteSolve-A_Unified_results',
                   help='Parent for fresh project directories')
    p.add_argument('--sectors',type=int,default=vm.SECTORS,help='Circumferential divisions, multiple of 8')
    p.add_argument('--axial',type=int,default=vm.AXIAL,help='Axial intervals per diameter')
    p.add_argument('--growth',type=float,default=vm.GROWTH)
    h = p.add_mutually_exclusive_group()
    h.add_argument('--yplus',type=float,default=vm.YPLUS,help='Estimated centroid y+')
    h.add_argument('--first',type=float,help='Override the normal first height, metres')
    p.add_argument('--cap',type=int,default=vm.CAP)
    p.add_argument('--tau-min',type=float,default=DEFAULT['tau_floor_s'],help='Physical minimum tau in seconds')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--outer',type=int,default=vm.CONTROLS['outer'])
    p.add_argument('--checkpoint',type=int,default=vm.CONTROLS['checkpoint_every'])
    p.add_argument('--vtu',type=int,default=vm.CONTROLS['vtu'])
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--plan',action='store_true',help='Print reference and mesh counts only')
    mode.add_argument('--check',action='store_true',help='Generate and validate without a GPU solve')
    mode.add_argument('--report',type=Path,help='Recompute the report for an existing run')
    return p


def request(args):
    g=bm.guidance(vm.D,vm.NU,vm.SPEED)
    first=(positive(args.first,'First height') if args.first is not None
           else float(f"{bm.target_height(g,args.yplus)[0]:.9g}"))
    req=dict(structured=True,source='cylinder',diameter=vm.D,length=vm.L,
             axial=args.axial,sectors=args.sectors,first=first,growth=args.growth,cap=args.cap)
    vm.check_request(req)
    p=symmetric_mesh.plan(req)
    dp=g['darcy']*.5*vm.RHO*vm.SPEED**2*vm.LENGTH_D
    print(f"Turbulent pipe   500D   |   Re {vm.RE:.4f}   |   50 m/s plug   |   Moody {dp:.3f} Pa   |   commercial code public data {vm.TARGET:g} Pa")
    print(f"{args.sectors} sectors × {args.axial}/D   |   {p['intervals'][0]} intervals   |   "
          f"{p['radial_rings']} wall ring{'s' if p['radial_rings']!=1 else ''}   |   {p['expected_tets']:,} tets   |   "
          f"h1 {first*1000:.6g} mm   |   estimated centroid y+ {first*g['u_tau_m_s']/(4*vm.NU):.2f}")
    if p['radial_rings']==1:
        print('Only one wall ring fits. Reduce the first height for multiple graded wall rings.')
    if p['expected_tets']>args.cap:
        raise ValueError('Mesh exceeds --cap. Reduce the resolution or explicitly raise the cap.')
    return req


def new_project(args,req):
    settings=dict(vm.CONTROLS,mode='perf13_simple',backend='gpu',physics='rans',scheme='steady',
                  wall='bf3',density=vm.RHO,nu=vm.NU,gpu=args.gpu,threads=args.threads,
                  tau_floor_s=args.tau_min)
    if args.engine=='p2p1':
        from p2p1.settings import DEFAULTS
        settings.update(DEFAULTS,mode='p2p1')
    if args.engine=='brp0':
        from brp0.settings import DEFAULTS
        settings.update(DEFAULTS,mode='brp0')
    settings.update(outer=args.outer,checkpoint_every=args.checkpoint,vtu=args.vtu)
    inlet=bm.inlet_defaults(vm.D,vm.NU,vm.RE)
    bc=dict(inlet=dict(type='inlet',speed=vm.SPEED,k=inlet['k'],omega=inlet['omega']),
            outlet=dict(type='outlet',pressure=0.),wall=dict(type='wall'))
    if args.gpu<0 or not 1<=args.threads<=256:raise ValueError('Check GPU index and thread count.')
    if args.outer<4:raise ValueError('Use at least four outer iterations.')
    from .unified_core import configure, group_faces
    import numpy as np
    ids={k:k for k in bc}
    _,bcs=group_faces({k:np.zeros((1,3),int) for k in ids},ids,bc,'rans')
    configure({},settings,bcs,'mesh.npz','solution')
    folder=args.root.expanduser().resolve()/('project_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    print('PROJECT',folder,flush=True)
    write(folder/'geometry_request.json',req)
    symmetric_mesh.run(req,folder,True)
    write(folder/'mesh_request.json',req)
    symmetric_mesh.run(req,folder,False)
    write(folder/'prepare.json',dict(settings=settings,conditions=bc,assignments=ids,benchmark_spec=vm.spec()))
    prepare(folder,folder)
    return folder


def main():
    args=parser().parse_args()
    if args.report:
        from .unified_core import read
        run=args.report.expanduser().resolve()
        if read(run/'case.json').get('benchmark_spec')!=vm.spec():
            raise ValueError('Select a 500D pipe run directory.')
        bm.report(run)
        return 0
    req=request(args)
    if args.plan:return 0
    folder=new_project(args,req)
    cmd=[str(folder),'--gpu',str(args.gpu),'--threads',str(args.threads)]
    if args.check:cmd.append('--check')
    if args.engine=='p2p1':
        from p2p1.runner import main as p2main
        cmd[0]=str(folder/'model.case')
        return p2main(cmd)
    if args.engine=='brp0':
        from brp0.runner import main as brmain
        cmd[0]=str(folder/'model.case')
        return brmain(cmd)
    return runner.main(cmd)


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,OSError) as exc:raise SystemExit(f'500D pipe: {exc}')
