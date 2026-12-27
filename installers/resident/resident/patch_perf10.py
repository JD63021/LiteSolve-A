# SPDX-License-Identifier: GPL-3.0-or-later
"""Apply narrowly scoped changes to the pinned PERF10 source, never to the original tree."""
from pathlib import Path
import shutil,sys
HERE=Path(__file__).resolve().parent

def replace(s,a,b):
    if s.count(a)!=1: raise RuntimeError('PERF10 source mismatch: '+a[:120])
    return s.replace(a,b,1)

def patch(root):
    root=Path(root);src=root/'src';wall=root/'wall_sst'
    for f in ('resident_fgmres_core.hpp','resident_fgmres_adapter.inc'):shutil.copy2(HERE/f,src/f)
    p=src/'simple_native.hpp';s=p.read_text()
    s=replace(s,'#pragma once','#pragma once\n#include <cstdlib>\n#include "resident_fgmres_core.hpp"')
    s=replace(s,'#include "perf6_trace.hpp"','#include "perf6_trace.hpp"\n#include "resident_fgmres_adapter.inc"')
    s=replace(s,'start=Clock::now();*done=0;p6trace.begin();','''start=Clock::now();*done=0;p6trace.begin();
#ifdef SMP_PMIS
if(perf5_prepared && perf5_skip_readback && std::getenv("NODALS_RESIDENT_FGMRES") && std::string(std::getenv("NODALS_RESIDENT_FGMRES"))=="1"){
 resident_solve_fg(w,off,colors,par,out,done);sync();solve_seconds=elapsed(start);return;
}
#endif
''')
    p.write_text(s)
    p=src/'simple_native.cpp';p.write_text(p.read_text()+'\n'+(HERE/'resident_native_test.inc').read_text())
    # Preserve validation for historic calls. New explicitly tagged integration may run
    # a general zero-outlet centroid mesh; its separate bridge verifies the supported BC contract.
    p=wall/'run_wall_sst.py';s=p.read_text()
    old="c.get('fixed_iterations') and c.get('fixed_run_outputs') and c.get('pipe50_diagnostics') and not c.get('vtu_every',0)"
    s=replace(s,old,"(c.get('resident_unified',False) or ("+old+"))")
    p.write_text(s)
    p=wall/'perf6_schedule.py';s=p.read_text();old="cfg.get('fixed_iterations') and cfg.get('fixed_run_outputs')"
    s=replace(s,old,"(cfg.get('resident_unified',False) or ("+old+"))")
    p.write_text(s)
    p=wall/'run_a4_adaptive.py';s=p.read_text()
    s=replace(s,"            full=p6.full(step)\n            pull=full or p6.checkpoint(step)","""            candidate=bool(cfg.get('resident_unified') and not fixed and step>=20 and max(change,kc,tc)<otol)
            full=p6.full(step) or candidate
            pull=full or p6.checkpoint(step) or (cfg.get('resident_unified') and due(step,cfg.get('vtu_every',0)))""")
    s=replace(s,"        if native.p7fixed:\n            if kit!=2",'''        if cfg.get('resident_unified') and resident and cfg.get('resident_linear')=='fgmres':
            st=np.zeros(6);native.sol.simple_resident_fg_stats.argtypes=[P];native.sol.simple_resident_fg_stats.restype=None;native.sol.simple_resident_fg_stats(ptr(st))
            row.update(fgmres_iterations=int(st[0]),fgmres_true_relative=float(st[1]),fgmres_initial=float(st[2]),fgmres_pressure_iterations=int(st[3]),fgmres_pressure_misses=int(st[4]),fgmres_vector_bytes=int(st[5]))
            print('RESIDENT_FGMRES it='+str(step)+' FG='+str(int(st[0]))+' true_rel='+str(st[1]),flush=True)
        if native.p7fixed:
            if kit!=2''')
    # Record total FG, physical SI pressure and preserve provenance for existing GUI tools.
    s=replace(s,"    d['perf6']=p6.stats()","""    d['perf6']=p6.stats()
    if cfg.get('resident_unified'):
        d.update(resident_engine='perf10',resident_linear=cfg['resident_linear'],flow_solver=cfg['flow_solver'],total_fgmres=sum(v.get('fgmres_iterations',0) for v in history),bootstrap_simple_steps=min(step,2),dp_Pa=float(d['dp'])*float(cfg.get('density',1.)),linear_convergence_checked=cfg['resident_linear']=='fgmres',pressure_targets_Pa={name:b.get('pressure_Pa',0.) for name,b in cfg.get('boundaries',{}).items() if b['type']=='pressure_outlet'})""")
    p.write_text(s)

if __name__=='__main__':patch(sys.argv[1])
