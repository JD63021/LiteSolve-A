# SPDX-License-Identifier: GPL-3.0-or-later
"""Short-pipe exact-solution (zero-source MMS) study, using assembled NodalS P1/P1."""
import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .unified_core import configure, integer, positive, read, write
from .symmetric_mesh import build_sweep

ID='poiseuille_mms'
DEFAULT=dict(diameter=.1,length_D=2.,Re=20.,nu=.001,density=1.,base=1,axial=4,
             levels=4,cap=500000,backend='gpu',gpu=1,threads=16,outer=120,
             tol=1.e-8,fg_tol=1.e-4,relax=.9)
ROOT=Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite'
OUTPUT=Path.home()/'Downloads/LiteSolve-A_Unified_results'
APP=Path(__file__).resolve().parents[1]


def publish(path,value):
    tmp=path.with_suffix('.tmp')
    write(tmp,value)
    tmp.replace(path)


def settings(d):
    c=dict(DEFAULT,**d)
    for k in ('diameter','length_D','Re','nu','density','tol','fg_tol','relax'):
        c[k]=positive(c[k],k)
    for k,lo,hi in [('levels',2,7),('base',1,32),('axial',2,512),('threads',1,256),
                    ('cap',1,10_000_000),('outer',1,100000)]:
        c[k]=integer(c[k],k,lo,hi)
    gpu=float(c['gpu'])
    if not gpu.is_integer() or not 0<=gpu<=64 or c['backend'] not in ('gpu','cpu'):
        raise ValueError('Select an assembled backend and valid GPU index.')
    c['gpu']=int(gpu)
    if max(c['tol'],c['fg_tol'])>=1 or c['relax']>1:
        raise ValueError('Use tolerances below one and relaxation at most one.')
    c['speed']=positive(c['nu']*c['Re']/c['diameter'],'Mean speed')
    c['length']=positive(c['length_D']*c['diameter'],'Pipe length')
    return c


def plan(c):
    """Each step doubles the axial, angular, central and radial counts."""
    rows=[]
    for level in range(c['levels']):
        n=c['base']*2**level
        nz=c['axial']*2**level
        nt=120*n*n*nz
        nv=(20*n*n+4*n+1)*(nz+1)
        h=(math.pi*c['diameter']**2*c['length']/(4*nt))**(1/3)
        rows.append(dict(level=level,sectors=8*n,axial=nz,tets=nt,nodes=nv,h_m=h))
    return rows


def mesh(c,r):
    n=r['sectors']//8
    if r['tets']>c['cap']:
        raise ValueError('Level exceeds the selected tetrahedron cap.')
    p=dict(quarter_n=n,radial_rings=n,transition_rows=n,
           widths_m=[.16*c['diameter']/n]*n,expected_tets=r['tets'],
           intervals=[r['axial'],0,0])
    req=dict(source='cylinder',diameter=c['diameter'],cap=c['cap'])
    X,E,faces,_=build_sweep(req,p,pipe_length_D=c['length_D'])
    if len(X)!=r['nodes'] or len(E)!=r['tets']:
        raise ValueError('Unexpected structured pipe dimensions.')
    return X,E,faces


def axial_speed(X,D,U):
    return 2*U*(1-4*np.sum(X[...,:2]**2,axis=-1)/D**2)


def inlet(X,faces,area,normals,nodes,bc,wall_nodes=()):
    """Interpolate the exact trace. Flux normalization would change the MMS."""
    if bc.get('profile')!=ID or not np.allclose(normals,[0.,0.,-1.],atol=1.e-7):
        raise ValueError('Expected the MMS inlet at z = 0.')
    v=np.zeros((len(nodes),3))
    v[:,2]=axial_speed(X[nodes],bc['diameter_m'],bc['speed_m_s'])
    v[np.isin(nodes,wall_nodes)]=0.
    return v


def outlet_load(X,F,c):
    """Consistent P1 integral of the exact tangential traction divided by density."""
    xyz=X[F]
    if not np.allclose(xyz[:,:,2],c['length'],rtol=1.e-11,atol=0):
        raise ValueError('Expected all outlet triangles on the final axial plane.')
    area=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
    t=-16*c['nu']*c['speed']/c['diameter']**2*xyz[:,:,:2]
    local=area[:,None,None]*(t+t.sum(axis=1,keepdims=True))/12
    load=np.zeros_like(X,dtype=float)
    np.add.at(load[:,:2],F.ravel(),local.reshape(-1,2))
    return load.T.ravel()


def worker(level):
    """One fresh process per level. Bind only the MMS inlet and outlet in this process."""
    spec=read(level/'request.json')
    root=Path(spec['solver_root'])
    c,r=spec['settings'],spec['grid']
    sys.path[:0]=[str(root),str(root/'generalized_cpu')]
    import run_unified as runner
    import RUN_GENERALIZED_CPU_LAMINAR as lam
    from generalized_patches import Ports
    from named_mesh import build_mesh
    from unified import ports_normal
    ports_normal.normal_values=inlet
    ports_normal.install(Ports)
    bcs=dict(inlet=dict(type='velocity_inlet',speed_m_s=c['speed'],profile=ID,
                        diameter_m=c['diameter'],normalize_flux=False),
             outlet=dict(type='pressure_outlet',pressure_Pa=0.,tangential_traction=ID),
             wall=dict(type='no_slip',monitor_traction=False))
    options=dict(c,physics='laminar',scheme='steady',mode='simple_full',
                 outer_tol=c['tol'],global_tol=c['tol'],report=1,fg_cap=300)
    cfg=configure(read(root/'cases_unified/laminar_pipe.case'),options,bcs,level/'mesh.npz',level)
    cfg['benchmark_spec']=dict(id=ID,**spec)
    cfg['adaptive_threads']=min(c['threads'],8)
    case=level/'launch.case'
    write(case,cfg)
    X,E,patches=mesh(c,r)
    m=build_mesh(X,E,patches,cfg)
    np.savez(level/'mesh.npz',**m)
    del X,E,patches,m
    original=lam.prepare_laminar

    def prepare(cfg,m):
        g=original(cfg,m)
        ids=np.unique(m['inlet_faces'])
        expected=axial_speed(g['X'][ids],c['diameter'],c['speed'])
        if not np.allclose(g['bc'][ids,2],expected,rtol=1.e-11,atol=1.e-12*c['speed']):
            raise ValueError('The solver changed the prescribed analytical inlet.')
        extra=outlet_load(g['X'],m['outlet_faces'],c)
        original_rhs=g['ports'].pressure_rhs
        def rhs(rho,unit=False):
            raw=original_rhs(rho,unit=unit)
            # Preserve the solver's independent unit-pressure-shift audit.
            return raw if unit else raw+extra
        g['ports'].pressure_rhs=rhs
        print('MMS exact nodal inlet and consistent symmetric-stress outlet active',flush=True)
        return g
    lam.prepare_laminar=prepare
    runner.worker(case)


def run_level(root,level,c,r):
    level.mkdir()
    publish(level/'request.json',dict(settings=c,grid=r,solver_root=str(root)))
    env=dict(os.environ,OMP_NUM_THREADS=str(c['threads']),OMP_DYNAMIC='false',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             NODALS_CPU_OMP_LIBDIR=str(root/'build/generalized_cpu'),
             CUDA_VISIBLE_DEVICES=str(c['gpu']) if c['backend']=='gpu' else '')
    cmd=[sys.executable,'-u','-m','nodals_gui.pipe_mms','--worker',str(level)]
    with (level/'run.log').open('w') as log:
        with subprocess.Popen(cmd,cwd=APP,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(('LAMINAR ','MMS ')):print(line,end='',flush=True)
            code=proc.wait()
    if code not in (0,3) or not (level/'result.json').exists():
        last=(level/'run.log').read_text().strip().splitlines()
        raise RuntimeError((last[-1] if last else f'Worker exited with code {code}')+' — see '+str(level/'run.log'))
    result=read(level/'result.json')
    if code or not result['converged']:
        raise RuntimeError(f"Level {r['level']} stopped at iteration {result['steps']} without convergence. Excluded from rates.")
    return result


def measure(level,c,r,result):
    from .mms_norms import norms
    with np.load(level/'checkpoint.npz',allow_pickle=False) as f:
        X,E,p,u,it=f['X'],f['E'],f['p'],f['u'],int(f['it'])
    if not result.get('converged') or it!=result['steps'] or len(E)!=r['tets'] or len(X)!=r['nodes']:
        raise ValueError('A matching, converged final field is required for a refinement rate.')
    info=norms(X,E,u,p,c)
    return dict(r,**info,steps=it,momentum=result['nonlinear_mom'],
                continuity=result['nonlinear_cont'],change=result['flow_change'],folder=level.name)


def plot_rates(fig,rows):
    from matplotlib.ticker import NullFormatter,NullLocator
    fig.clear()
    panels=fig.subplots(1,2)
    for ax,(name,label,units,order,color) in zip(panels,[
            ('velocity','Velocity',r'm$^{5/2}$/s',2.,'#146e81'),
            ('pressure','Shifted pressure',r'Pa m$^{3/2}$',1.5,'#aa5908')]):
        ax.set_title(label,loc='left',weight='bold',fontsize=11)
        ax.set_xlabel('Nominal spacing h [m]')
        ax.set_ylabel(f'L² error [{units}]')
        ax.grid(alpha=.2)
        if not rows:
            ax.text(.5,.5,'Waiting for the first converged mesh',ha='center',va='center',transform=ax.transAxes)
            continue
        h=np.array([d['h_m'] for d in rows])
        e=np.array([d[name+'_L2'] for d in rows])
        if len(h)>1 and np.all(e>0):
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.plot(h,e[0]*(h/h[0])**order,ls='--',color='#73777b',lw=1.6,
                    label=f'Order {order:g} guide')
        rate=rows[-1][name+'_order']
        label='Measured' if rate is None else f'Measured  •  latest order {rate:.3f}'
        ax.plot(h,e,'o-',ms=6,lw=2,color=color,label=label)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(h,[f'{x:.3g}' for x in h],rotation=25 if len(h)>4 else 0,fontsize=9)
        ax.set_xlim(h[0]*1.12,h[-1]/1.12)
        ax.legend(fontsize=9)


def export(folder,summary):
    rows=summary['rows']
    if rows:
        tmp=folder/'convergence.tmp.csv'
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(folder/'convergence.csv')
    publish(folder/'summary.json',summary)


def save_plot(folder,rows):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig=Figure(figsize=(11,4.6),layout='constrained')
        FigureCanvasAgg(fig)
        plot_rates(fig,rows)
        fig.suptitle('Hagen–Poiseuille   •   P1/P1 mesh convergence',fontsize=15)
        fig.savefig(folder/'convergence.png',dpi=170)
    except ImportError:
        print('Matplotlib unavailable in solver Python. The GUI can plot the saved errors.',flush=True)


def create(parent,root,c):
    parent=Path(parent).expanduser().resolve()
    root=Path(root).expanduser().resolve()
    for file in ('run_unified.py','RUN_GENERALIZED_CPU_LAMINAR.py','cases_unified/laminar_pipe.case'):
        if not (root/file).is_file():
            raise ValueError(f'Select the installed NodalS Stage 1 solver folder. Missing {root/file}')
    c=settings(c)
    last=plan(c)[-1]
    if last['tets']>c['cap']:
        raise ValueError(f"The finest mesh needs {last['tets']:,} tetrahedra. Reduce the levels or increase the per-mesh cap.")
    folder=parent/datetime.now().strftime('pipe_mms_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    publish(folder/'study.json',dict(id=ID,settings=c,solver_root=str(root)))
    return folder


def study(folder):
    from .mms_norms import add_rates
    req=read(folder/'study.json')
    if req.get('id')!=ID or (folder/'summary.json').exists():
        raise ValueError('Choose a fresh pipe MMS study folder.')
    c=settings(req['settings'])
    grids=plan(c)
    root=Path(req['solver_root'])
    if grids[-1]['tets']>c['cap']:raise ValueError('Finest grid exceeds the requested cap.')
    summary=dict(req,grids=grids,rows=[],status='running',current=0)
    rows=summary['rows']
    print('OUTPUT',folder,flush=True)
    if c['Re']>=2300:print('The analytical solution assumes laminar flow throughout.',flush=True)
    try:
        for r in grids:
            i=r['level']
            summary.update(current=i)
            export(folder,summary)
            print(f"Level {i}   {r['tets']:,} tets   h = {r['h_m']:.6g} m",flush=True)
            level=folder/f'level_{i:02d}'
            result=run_level(root,level,c,r)
            row=measure(level,c,r,result)
            add_rates(row,rows[-1] if rows else None)
            rows.append(row)
            export(folder,summary)
            rates='' if not i else '   orders '+' / '.join(f'{x:.4f}' if x is not None else 'undefined' for x in (row['velocity_order'],row['pressure_order']))
            print(f"L²   velocity {row['velocity_L2']:.7e}   shifted pressure {row['pressure_L2']:.7e}"+rates,flush=True)
        save_plot(folder,rows)
    except (Exception,KeyboardInterrupt) as error:
        stopped=isinstance(error,KeyboardInterrupt) or (folder/'stop').exists()
        summary.update(status='stopped' if stopped else 'failed',message=str(error))
        export(folder,summary)
        raise
    summary.update(status='complete')
    export(folder,summary)
    print('CONVERGENCE',folder/'convergence.csv',flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--study',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--solver-root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    for k,v in DEFAULT.items():
        parser.add_argument('--'+k.lower().replace('_','-'),dest=k,type=type(v),default=v,help=f'default {v}')
    args=vars(parser.parse_args())
    level=args.pop('worker')
    if level is not None:
        worker(level)
        return
    folder=args.pop('study')
    output=args.pop('output')
    root=args.pop('solver_root')
    try:
        if folder is None:folder=create(output,root,args)
        study(folder.resolve())
    except (ValueError,RuntimeError,OSError) as err:
        parser.exit(1,str(err)+'\n')


if __name__=='__main__':
    main()
