# SPDX-License-Identifier: GPL-3.0-or-later
"""Make PERF10's zero-production audit scale aware; preserve all other checks."""
from pathlib import Path
import shutil,sys
HERE=Path(__file__).resolve().parent

def replace(s,a,b):
    if s.count(a)!=1:raise RuntimeError('Unexpected pinned source; missing/ambiguous anchor '+repr(a[:100]))
    return s.replace(a,b,1)

def transform(s):
    if 'RESIDENT_K_RHS_AUDIT_V41' in s:raise RuntimeError('Audit patch already applied')
    s=replace(s,'t=time.perf_counter();saved=self.stats.copy();den=self.nut_den;checks={}', '''t=time.perf_counter();saved=self.stats.copy();den=self.nut_den;checks={}
  # RESIDENT_K_RHS_AUDIT_V41: compare near-zero production on a physical load scale.
  from resident_audit import k_load_scale,k_rhs_error,shear_probe,FLOOR_FRACTION
  kscale=k_load_scale(self.x,self.cells[:,:4],k,tau)''')
    s=replace(s,"   if err>tol:raise RuntimeError(f'PERF3 frozen parity failed {name}: {err:.4e} > {tol:.4e}')",'''   if name=='scalar_v0_rhs':
    err,detail=k_rhs_error(a,b,kscale,tol)
    print('PERF3_K_RHS_AUDIT',detail,flush=True)
    checks[name]=err
   if err>tol:raise RuntimeError(f'PERF3 frozen parity failed {name}: {err:.4e} > {tol:.4e}; reference norm={np.linalg.norm(a):.6e}; actual norm={np.linalg.norm(b):.6e}; difference norm={np.linalg.norm(a-b):.6e}')''')
    s=replace(s,'   enable(0);self.nut_den=None;a=self._nut_dedicated(u,k,tau);da=self.nut_den.copy()', '''   # Even when the actual startup has zero production, test a nonzero source
   # on this exact mesh using a separate frozen synthetic shear field.
   probe=shear_probe(self.x,u,k,tau)
   enable(0);a,f=self._scalar(probe,k,tau,0)
   enable(1);b,g=self._scalar(probe,k,tau,0)
   if float(np.linalg.norm(f))<=FLOOR_FRACTION*kscale:raise RuntimeError('Manufactured shear audit did not generate a resolvable k production load')
   matrix('scalar_v0_shear_matrix',a,b,1e-10);compare('scalar_v0_shear_rhs',f,g,1e-10)
   print('PERF3_K_SHEAR_AUDIT',{'reference_norm':float(np.linalg.norm(f)),'actual_norm':float(np.linalg.norm(g)),'relative_error':checks['scalar_v0_shear_rhs']},flush=True)
   del a,b,f,g,probe
   enable(0);self.nut_den=None;a=self._nut_dedicated(u,k,tau);da=self.nut_den.copy()''')
    return s

def patch(root,original=None):
    p=Path(root)/'wall_sst/native_a4_adaptive.py'
    current=p.read_text()
    if original is None:original=current
    wanted=transform(original)
    if current not in (original,wanted):raise RuntimeError('Unexpected local native_a4_adaptive.py modifications; preserving file')
    if current!=wanted:p.write_text(wanted)
    dst=p.parent/'resident_audit.py';src=HERE/'resident_audit.py'
    if dst.exists() and dst.read_bytes()!=src.read_bytes():raise RuntimeError('Unexpected existing resident_audit.py; preserving file')
    if not dst.exists():shutil.copy2(src,dst)

if __name__=='__main__':patch(sys.argv[1])
