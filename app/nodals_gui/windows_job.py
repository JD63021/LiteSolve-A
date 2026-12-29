# SPDX-License-Identifier: GPL-3.0-or-later
"""Stop only this launch and its children, even when the GUI is closed."""
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4


def supervise_native(command,env,token,requested,cooperative):
    import win32api
    import win32job
    import win32con
    # Some pywin32 builds require a string. Never share a kill-on-close job
    # between independent scans, solvers or LiteSolve windows.
    job=win32job.CreateJobObject(None, 'Local\\LiteSolve-A-' + uuid4().hex)
    code=win32job.JobObjectExtendedLimitInformation
    limits=win32job.QueryInformationJobObject(job,code)
    limits['BasicLimitInformation']['LimitFlags'] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job,code,limits)
    # The gate cannot create a child until Windows has attached it to the job.
    # This leaves concurrent LiteSolve sessions and their MPI ranks alone.
    gate=[sys.executable,'-u','-m','nodals_gui.windows_job',*command]
    with subprocess.Popen(gate,stdin=subprocess.PIPE,env=env) as proc:
        try:
            child=win32api.OpenProcess(win32con.PROCESS_SET_QUOTA|win32con.PROCESS_TERMINATE,False,proc.pid)
            try:
                win32job.AssignProcessToJobObject(job,child)
            finally:
                child.Close()
            proc.stdin.write(b'1')
            proc.stdin.close()
            while proc.poll() is None:
                if requested() or Path(str(token)+'.force').exists() or (token.exists() and not cooperative):
                    print('Stopping this LiteSolve job. Completed snapshots remain available.',flush=True)
                    win32job.TerminateJobObject(job,130)
                    proc.wait()
                    return 130
                time.sleep(.1)
            return proc.returncode
        finally:
            job.Close()
            if proc.poll() is None:
                proc.kill()


if __name__=='__main__':
    if sys.stdin.buffer.read(1)!=b'1':
        raise SystemExit(130)
    raise SystemExit(subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL))
