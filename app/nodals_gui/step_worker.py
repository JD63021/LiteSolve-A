# SPDX-License-Identifier: GPL-3.0-or-later
"""Use the installed resident engine, with a separate velocity-only Dirichlet map."""
import json
import os
from pathlib import Path
import sys
import types
import numpy as np

def velocity_dofs(m,inlet,n):
    fixed=inlet.copy()
    sides=np.unique(np.vstack([m['patch_left'],m['patch_right']]))
    if not len(sides) or len(fixed)!=n:raise ValueError('Missing step sidewalls')
    if np.any(m['initial_velocity'][sides]) or np.any(m['inlet_velocity'][sides]):
        raise ValueError('Step sidewall velocities must start at zero')
    fixed[sides]=True
    free=np.flatnonzero(~fixed)
    if not len(free):raise ValueError('No free velocity degrees of freedom')
    print('VE_NO_SLIP',len(sides),'fixed sidewall nodes,',len(free),'free velocity nodes',flush=True)
    return np.concatenate([free+i*n for i in range(3)])

def adapt(source):
    # Match the isolated PERF10 implementation exactly. Changing 'inlet' itself
    # would incorrectly fix the turbulence variables to inlet values on the sides.
    anchor='uf=np.concatenate([np.flatnonzero(~inlet)+a*n for a in range(3)]);freek=np.flatnonzero(~inlet)'
    if source.count(anchor)!=1:
        raise RuntimeError('Unsupported resident velocity map. Expected the LiteSolve-A PERF10 runner.')
    return source.replace(anchor,'uf=velocity_dofs(m,inlet,n);freek=np.flatnonzero(~inlet)')

def main():
    wall=Path(sys.argv[1]).resolve()
    case=Path(sys.argv[2]).resolve()
    cfg=json.loads(case.read_text())
    b=cfg['benchmark_spec']
    if b['id']!='vogel_eaton_step' or b['sides']!='zero_velocity':raise ValueError('Wrong step worker')
    if not all(cfg['boundaries'][name].get('velocity_constraint')=='zero' for name in ('left','right')):
        raise ValueError('Missing step side velocity constraints')
    os.chdir(wall)
    sys.path.insert(0,str(wall))
    from run_wall_sst import resolve
    from a4_scalar_fgs import install
    path=wall/'run_a4_adaptive.py'
    # This process alone loads the adjusted Python driver. Never alter the user's checkout.
    driver=types.ModuleType('run_a4_adaptive')
    driver.__file__=str(path)
    driver.velocity_dofs=velocity_dofs
    sys.modules[driver.__name__]=driver
    exec(compile(adapt(path.read_text()),str(path),'exec'),driver.__dict__)
    cfg=resolve(cfg)
    install(driver.Native,cfg)
    return driver.run(cfg)

if __name__=='__main__':sys.exit(main())
