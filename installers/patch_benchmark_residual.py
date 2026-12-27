# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in Python-only stable residual denominator. Historic PERF10 unchanged."""
import math
ANCHOR='    history=[];base=None;converged=False;loopstart=time.perf_counter();last_diag=None'
OLD='base=local if base is None else base'
NEW='base=benchmark_residual_base(local) if base is None else base'
TAG='    # M5: inlet-flux reference only for explicitly tagged 50D benchmarks.'
BODY='''
    # M5: inlet-flux reference only for explicitly tagged 50D benchmarks.
    # Preserve the original local residuals for all frozen operator audits.
    def benchmark_residual_base(local):
        if not cfg.get('resident_unified') or cfg.get('benchmark_spec',{}).get('id')!='smooth_pipe_50D':
            return local
        floor=float(cfg['benchmark_continuity_scale'])
        if not np.isfinite(floor) or floor<=0:
            raise ValueError('Invalid benchmark continuity reference')
        scale=(local[0],max(local[1],floor))
        print('BENCHMARK_RESIDUAL_BASE',scale,'raw_initial',local,'inlet_load_l2',floor,flush=True)
        return scale
'''
def patch(s):
    if TAG in s:
        if s.count(NEW)!=3 or s.count(TAG)!=1:raise ValueError('Partial M5 residual patch')
        return s
    if "d.update(resident_engine='perf10'" not in s or "cfg.get('resident_unified')" not in s or s.count(ANCHOR)!=1 or s.count(OLD)!=3:raise ValueError('Expected exact M4.1 resident runner anchors; no changes made')
    return s.replace(ANCHOR,ANCHOR+BODY,1).replace(OLD,NEW)
