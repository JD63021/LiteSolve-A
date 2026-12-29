# SPDX-License-Identifier: GPL-3.0-or-later
"""Process-local NodalS Stage 1 adapter. The user's installation stays untouched."""
from pathlib import Path
import os
import sys


def publish_fields(cfg,out,step,X,E,U,p,zero):
    import numpy as np
    if step==1 or step%int(cfg['checkpoint_every'])==0:
        tmp=out/'pipe.partial.npz'
        np.savez(tmp,X=X,E=E,u=U,p=p,nut=zero,it=step)
        tmp.replace(out/'checkpoint.npz')
    if step%int(cfg['vtu_every'])==0:
        from laminar_vtu import write_vtu
        write_vtu(out/'vtu'/f'flow_{step:06d}.vtu',X,E,U,p,float(cfg['density']))


def install(root):
    """Add a checkpoint callback at the installed runner's completed iteration."""
    import inspect
    import numpy as np
    from nodals_gui.poiseuille import normal_values
    sys.path.insert(0,str(root/'generalized_cpu'))
    from unified import ports_normal
    import RUN_GENERALIZED_CPU_LAMINAR as lam
    ports_normal.normal_values=normal_values
    original=lam.prepare_laminar
    def prepare(cfg,m):
        fields=original(cfg,m)
        inlet=np.unique(m['inlet_faces'])
        if not np.allclose(fields['bc'][inlet],m['inlet_velocity'][inlet],rtol=1.e-11,atol=1.e-14):
            raise RuntimeError('Stage 1 failed to preserve the parabolic inlet. Check the selected solver folder.')
        print('POISEUILLE inlet verified at',len(inlet),'nodes',flush=True)
        return fields
    # The installed steady laminar runner normally saves fields only at exit.
    # Reuse its exact implementation. Fail explicitly on an incompatible version.
    code=inspect.getsource(lam.run)
    marker="        history.append(row);atomic(out/'history.json',history)"
    if code.count(marker)!=1 or 'U=u.reshape(3,n).T' not in code:
        raise RuntimeError('Unrecognized Stage 1 laminar solver. Expected the unified steady laminar history writer.')
    code=code.replace(marker,marker+'\n        publish_fields(cfg,out,step,X,E,U,p,zero)')
    scope=dict(vars(lam),prepare_laminar=prepare,publish_fields=publish_fields)
    exec(compile(code,'<NodalS steady pipe with checkpoints>','exec'),scope)
    lam.run=scope['run']


def main():
    if '--worker' in sys.argv:
        root=Path(os.environ['LITESOLVE_PIPE_ROOT'])
    else:
        root=Path(sys.argv.pop(1)).expanduser().resolve()
        os.environ['LITESOLVE_PIPE_ROOT']=str(root)
    sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(root)]
    import run_unified as runner
    if Path(runner.ROOT).resolve()!=root:
        raise RuntimeError('The selected Stage 1 folder does not match the imported solver.')
    if '--worker' in sys.argv:
        install(root)
    else:
        # Let Stage 1 create the normal run directory and CUDA/OMP environment,
        # with this same adapter as its worker entry point.
        runner.__file__=str(Path(__file__).resolve())
    runner.main()


if __name__=='__main__':
    main()
