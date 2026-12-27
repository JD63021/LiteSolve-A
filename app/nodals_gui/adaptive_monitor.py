# SPDX-License-Identifier: GPL-3.0-only
import re,math
_PATTERNS=[re.compile(r'RESIDUAL it=(\d+) mom=(\S+) cont=(\S+)'),re.compile(r'outer=(\d+) .*?global_mom=(\S+) global_cont=(\S+)'),re.compile(r'\bit\s+(\d+)\s*\|\s*mom\s+(\S+)\s+cont\s+(\S+)')]
def residual(line):
    for p in _PATTERNS:
        m=p.search(line)
        if m:
            try:
                it=int(m[1]);a,b=float(m[2]),float(m[3]);return (it,a,b) if all(math.isfinite(x) and x>=0 for x in (a,b)) else None
            except ValueError:return None
    return None
