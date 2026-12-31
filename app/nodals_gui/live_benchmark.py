# SPDX-License-Identifier: GPL-3.0-or-later
"""Compute a separate report from one atomically published checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .unified_core import read,write
from .unified_benchmark import LAMINAR_ID,PIPE_ID,PIPE_500D_ID,SUDO_ID,CHOI_ID,AHMED_ID,STEP_IDS


def stamp(stat):
    return [stat.st_dev,stat.st_ino,stat.st_mtime_ns,stat.st_size]


def file_stamp(path):
    try:
        return stamp(path.stat())
    except FileNotFoundError:
        return None


def revision(run):
    return [file_stamp(run/'checkpoint.npz'),file_stamp(run/'result.json')]


def diagnostic_state(run,step):
    # Result JSON may still be in progress. Only a matching final record can
    # mark this field converged. History is optional and may lag the checkpoint.
    try:
        result=read(run/'result.json')
        if isinstance(result,dict) and result.get('steps')==step:
            return result,True
    except (OSError,ValueError):
        pass
    try:
        history=read(run/'history.json')
        for row in reversed(history):
            if row.get('it',row.get('step'))==step:
                value=float(row.get('yp'))
                if math.isfinite(value):
                    return dict(yp=value),False
                break
    except (OSError,ValueError,TypeError,AttributeError):
        pass
    return {},False


def snapshot(run,kind):
    """Keep the published file descriptor open through all lazy NPZ reads."""
    run=Path(run).expanduser().resolve()
    cfg=read(run/'case.json')
    if kind not in (LAMINAR_ID,PIPE_ID,PIPE_500D_ID,SUDO_ID,CHOI_ID,AHMED_ID,*STEP_IDS) or cfg.get('benchmark_spec',{}).get('id')!=kind:
        raise ValueError('Choose the matching LiteSolve-A benchmark run directory')
    if kind==LAMINAR_ID:
        from . import poiseuille as backend
    elif kind in (PIPE_ID,PIPE_500D_ID):
        from . import unified_benchmark as backend
    elif kind in STEP_IDS:
        from . import step_report as backend
    elif kind==AHMED_ID:
        from . import unified_ahmed as backend
    elif kind==CHOI_ID:
        from . import choi_report as backend
    else:
        from . import sudo_report as backend
    with (run/'checkpoint.npz').open('rb') as handle, np.load(handle,allow_pickle=False) as cp:
        sig=[stamp(os.fstat(handle.fileno())),file_stamp(run/'result.json')]
        step=int(cp['it'])
        result,final=diagnostic_state(run,step)
        with np.load(run/Path(cfg['mesh']).expanduser(),allow_pickle=False) as mesh:
            output=backend.compute(mesh,cp,cfg,result)
        # No solver writes in place, but reject any unexpected non-atomic write.
        if stamp(os.fstat(handle.fileno()))!=sig[0]:
            raise ValueError('Checkpoint changed in place. Try the next saved field.')
    if kind in (PIPE_ID,PIPE_500D_ID,LAMINAR_ID):
        output['run']=str(run)
        output=(output,)
    data=output[0]
    if kind in STEP_IDS:
        from .step_comparison import viewed_history
        data['viewed_history']=viewed_history(run,data)
    data['live_checkpoint']=True
    data['final_checkpoint']=final
    base=run/'benchmark_live'
    base.mkdir(exist_ok=True)
    # Publish complete bundles. Only figures and tables are archived, never
    # a second copy of the full mesh, field, or solver case.
    with tempfile.TemporaryDirectory(dir=base,prefix='.reading-') as temp:
        folder=Path(temp)
        backend.write_report(folder,*output)
        status='final' if final else 'interim'
        # A late result or a manually refreshed matching history row can
        # supply new diagnostics without changing the checkpoint itself.
        key=json.dumps([sig,data['reported_centroid_yplus']]).encode()
        tag=hashlib.blake2s(key,digest_size=8).hexdigest()
        target=base/f'it_{step:06d}_{status}_{tag}'
        manifest=dict(kind=kind,step=step,revision=sig,folder=target.name,final=final)
        write(folder/'snapshot.json',manifest)
        try:
            folder.rename(target)
        except OSError:
            # A manual refresh or a second viewer may have published this
            # checkpoint already. No already-visible files are replaced.
            if not (target/'snapshot.json').is_file() or read(target/'snapshot.json')!=manifest:
                raise
    return manifest


if __name__=='__main__':
    import signal
    import sys
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    if hasattr(os,'nice'):
        os.nice(5)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('kind',choices=(LAMINAR_ID,PIPE_ID,PIPE_500D_ID,SUDO_ID,CHOI_ID,AHMED_ID,*STEP_IDS))
    args=parser.parse_args()
    print('LIVE_BENCHMARK '+json.dumps(snapshot(args.run,args.kind)),flush=True)
