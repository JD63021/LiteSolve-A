from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
a='[a.shape[0] for a in native._unified_solver.splan.A]'
b='[a.shape[0] for a in (native._unified_solver.splan or native._unified_solver.kplan).A]'
if s.count(a)!=1:raise RuntimeError('RANS result anchor mismatch')
p.write_text(s.replace(a,b))
