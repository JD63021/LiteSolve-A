"""Linux solver supervisor. Stop token affects only this private process group.

It gives the solver a chance to respond to SIGINT, then terminates the group.
It does not promise that the numerical solver writes a new checkpoint on stop.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def group_alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(proc, grace=5.0):
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 3.), (signal.SIGKILL, 1.)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        until = time.monotonic() + wait
        while time.monotonic() < until:
            proc.poll()
            if not group_alive(proc.pid):
                break
            time.sleep(.1)
        if not group_alive(proc.pid):
            break
    proc.wait()


def supervise(token, command, cooperative=False):
    token = Path(token)
    if token.exists():
        return 130
    requested = False
    def stop(*_):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    env = dict(os.environ)
    env.pop("NODALS_GUIDED_STOP_FILE", None)
    if cooperative:
        env["NODALS_GUIDED_STOP_FILE"] = str(token)
    if sys.platform=="win32":
        from .windows_job import supervise_native
        return supervise_native(command,env,token,lambda:requested,cooperative)
    proc = subprocess.Popen(command, start_new_session=True, env=env)
    while True:
        if requested or Path(str(token)+".force").exists() or (token.exists() and not cooperative):
            print('STOP requested; interrupting the solver process group.', flush=True)
            stop_group(proc)
            print('STOP complete. Only already-written snapshots are guaranteed.', flush=True)
            return 130
        status = proc.poll()
        if status is not None:
            # A failed launcher must not leave a native child running.
            if group_alive(proc.pid):
                stop_group(proc)
            return status if status >= 0 else 128 - status
        time.sleep(.1)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit('Usage: managed_run STOP_TOKEN COMMAND [ARGS...]')
    cooperative = sys.argv[2] == "--cooperative"
    raise SystemExit(supervise(sys.argv[1], sys.argv[3:] if cooperative else sys.argv[2:], cooperative))
