# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical settings shared by the GUI and the CPU MPI case reader."""
import math

# Keep the signed 32-bit counters in the native iteration loops in range.
MAX_COUNT = 2**31-2


def defaults():
    return dict(momentum_sweeps=2, k_sweeps=2, tau_sweeps=2, momentum_refresh_every=2,
                pressure_rtol=.1, pressure_atol=0., pressure_maxiter=60,
                amg_sweeps=1, amg_level_sweeps=[], amg_l1_omega=1.,
                amg_rebuild_every=50, amg_refresh_fine=True, amg_interp_max=4,
                pressure_mode='mixed', pressure_profile=False)


def validate_numerics(c):
    """Numbers in prepared cases are typed JSON, including optional overrides."""
    def finite(key):
        x=c.get(key)
        if type(x) not in (int,float) or not math.isfinite(x):
            raise ValueError(f'{key} must be a finite number.')
        return x
    rtol=finite('pressure_rtol')
    atol=finite('pressure_atol')
    if not 0<=rtol<=1 or atol<0 or (rtol==0 and atol==0):
        raise ValueError('Use RTOL from 0 to 1 and ATOL ≥ 0. At least one must be positive.')
    if not 0<finite('amg_l1_omega')<=1:
        raise ValueError('L1 Jacobi damping must be greater than 0 and at most 1.')
    levels=c.get('amg_level_sweeps')
    if not isinstance(levels,list):
        raise ValueError('amg_level_sweeps must be a list starting at level 0.')
    for level,value in enumerate(levels):
        if value is not None and (type(value) is not int or not 1<=value<=MAX_COUNT):
            raise ValueError(f'AMG level {level} needs a positive integer or null for the default.')
    counts=['momentum_sweeps','momentum_refresh_every','pressure_maxiter',
            'amg_sweeps','amg_rebuild_every']
    if c.get('scalar_solver','fgs-fixed')=='fgs-fixed':
        counts.extend(['k_sweeps','tau_sweeps'])
    for key in counts:
        if type(c.get(key)) is not int or not 1<=c[key]<=MAX_COUNT:
            raise ValueError(f'{key} must be a positive integer.')
    if type(c.get('amg_interp_max',4)) is not int or c.get('amg_interp_max',4) not in range(1,5):
        raise ValueError('AMG interpolation cap must be an integer from 1 to 4.')
    for key in ('amg_refresh_fine','pressure_profile'):
        if type(c.get(key,False)) is not bool:
            raise ValueError(f'{key} must be true or false.')


def validated_options(overrides=None):
    values=defaults()
    if overrides is not None:
        if not isinstance(overrides,dict) or (set(overrides)-set(values)):
            raise ValueError('Unknown MPI numerical settings. Reopen the solver controls.')
        values.update(overrides)
    if values['pressure_mode'] not in ('mixed','schur'):
        raise ValueError('Choose mixed or double precision AMG.')
    validate_numerics(values)
    return values


def resolved_sweeps(c,levels):
    """Return one entry per constructed level. The direct level has no smoother."""
    overrides=c['amg_level_sweeps']
    return [(overrides[i] if i<len(overrides) and overrides[i] is not None else c['amg_sweeps'])
            for i in range(levels-1)]+[0]
