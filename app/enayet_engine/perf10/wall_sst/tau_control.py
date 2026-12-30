# SPDX-License-Identifier: GPL-3.0-or-later
"""Set the launch-time reciprocal-frequency floor before the first scalar projection."""
import ctypes as ct
import math

def configure_floor(native, cfg, seconds_per_unit=1.):
    # Previously written cases leave the original numerical bound intact.
    seconds=float(cfg.get('tau_floor_s',1.e-8*seconds_per_unit))
    value=seconds/seconds_per_unit
    if not (math.isfinite(value) and 0<value<1.e4 and ct.c_float(value).value>0):
        raise ValueError('Invalid τ floor. Use positive seconds below the solver upper limit.')
    if (1/value)**2 > 3.4028234e38:
        raise ValueError('The τ floor is too small for the FP32 squared frequency. Try 1e-12 s.')
    fn=native.lib.rans_set_tau_floor
    fn.argtypes=[ct.c_double]
    fn.restype=ct.c_int
    rc=fn(value)
    if rc:raise RuntimeError(f'Tau floor upload failed (code {rc})')
    native.tau_floor=value
    print(f'TAU_FLOOR {seconds:.9g} s   solver units {value:.9g}',flush=True)
    return value
