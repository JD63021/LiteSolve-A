# SPDX-License-Identifier: GPL-3.0-or-later
"""Best-effort sampling of this worker's GPU allocations, including failed runs."""
from contextlib import contextmanager
import json
import shutil
import subprocess
from threading import Thread


def collect(lines, pid, stats):
    for row in lines:
        key, _, value = row.strip().partition(',')
        if key.strip() != str(pid):
            continue
        try:
            used = int(value)
        except ValueError:
            continue
        if used >= 0:
            stats['samples'] += 1
            stats['sampled_peak_MiB'] = max(used, stats['sampled_peak_MiB'] or 0)


@contextmanager
def sample_gpu(uuid, pid, folder, log, engine='PERF13'):
    stats = dict(gpu_uuid=uuid, worker_pid=pid, interval_ms=200, samples=0, sampled_peak_MiB=None)
    from lite_runtime import nvidia_smi
    cmd = [nvidia_smi() or 'nvidia-smi','-i',uuid,'--query-compute-apps=pid,used_gpu_memory',
           '--format=csv,noheader,nounits','-lms',str(stats['interval_ms'])]
    if shutil.which('stdbuf'):
        cmd = ['stdbuf','-oL',*cmd]
    try:
        sampler = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        sampler = None
    if sampler:
        reader = Thread(target=collect, args=(sampler.stdout,pid,stats), daemon=True)
        reader.start()
    try:
        yield
    finally:
        if sampler:
            sampler.terminate()
            try:
                sampler.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()
            reader.join()
            sampler.stdout.close()
        peak = stats['sampled_peak_MiB']
        report = f'{engine} sampled worker VRAM peak ' + (f'{peak} MiB' if peak is not None else 'unavailable')
        print(report,flush=True)
        log.write(report+'\n')
        (folder/'memory.json').write_text(json.dumps(stats,indent=2)+'\n')
