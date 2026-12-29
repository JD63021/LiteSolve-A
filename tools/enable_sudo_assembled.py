#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional one-time Python inlet update for pre-existing assembled installations."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

BASE = 'e3b76c5eb0e49ae85086d706eab61063222b5423f0270b0c02e34f4d1e33e464'
SUDO = 'd9867f24f651b9cf16e78078b78541622995de65a3b8968d7ff5bf2f19df3f69'
ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver-root',type=Path,default=Path.home()/'NodalS_UNIFIED_STAGE1/turbulence/nodals_lite')
    parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    path=args.solver_root.expanduser().resolve()/'unified/ports_normal.py'
    backup=path.with_name('ports_normal.before_choi.py.bak')
    if path.is_symlink() or not path.is_file():
        parser.error('Select a beta solver folder containing unified/ports_normal.py')
    old=path.read_bytes()
    new=(ROOT/'solver_overlays/nodals_lite_stage1/unified/ports_normal.py').read_bytes()
    if args.restore:
        if old!=new or not backup.is_file() or hashlib.sha256(backup.read_bytes()).hexdigest() not in (BASE,SUDO):
            parser.error('The current inlet or original backup differs from the expected version')
        new=backup.read_bytes()
    else:
        if old==new:
            print('Assembled Sudo and Choi support is already enabled.')
            return
        if hashlib.sha256(old).hexdigest() not in (BASE,SUDO):
            parser.error('Different local inlet adapter. No changes were made. Resident mode remains available.')
        if backup.exists():
            if backup.read_bytes()!=old:parser.error('The existing backup is different')
        else:
            with backup.open('xb') as f:f.write(old)
        print('Original saved in',backup)
    compile(new,str(path),'exec')
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(new)
    temp=Path(f.name)
    try:
        temp.chmod(path.stat().st_mode & 0o777)
        if path.read_bytes()!=old:raise RuntimeError('Inlet adapter changed during update')
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)
    print('Updated',path)

if __name__=='__main__':main()
