# SPDX-License-Identifier: GPL-3.0-or-later
"""Local build and setup checks. Nothing here starts an MPI or GPU solve."""
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/'app'
sys.path.insert(0,str(APP))


def run(args,log,env=None):
    with subprocess.Popen([sys.executable,'-X','utf8','-u',*map(str,args)],cwd=ROOT,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                          encoding='utf-8',errors='replace') as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            log.write(line)
            log.flush()
        if proc.wait():
            raise RuntimeError('Failed command '+subprocess.list2cmdline(list(map(str,args))))


def check_dll(path,*symbols):
    handle=ctypes.CDLL(str(path))
    for name in symbols:
        getattr(handle,name)


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--gpu',action='store_true')
    group.add_argument('--check',action='store_true')
    group.add_argument('--launcher-only',action='store_true')
    a=ap.parse_args()
    label='gpu' if a.gpu else 'check' if a.check else 'setup'
    filename=ROOT/('windows-'+label+'.log')
    with filename.open('w',encoding='utf-8') as log:
        def note(*args):
            print(*args,flush=True)
            print(*args,file=log,flush=True)
        try:
            if sys.platform!='win32' or sys.maxsize<=2**32:
                raise RuntimeError('Use Windows x64 with 64-bit CPython.')
            note('LiteSolve-A Windows',label,sys.version)
            from lite_runtime import mpi_executable
            from cpu_mpi.settings import physical_cores
            from build import MPI_BIN,GPU_BIN
            import win32job, win32con, gmsh, vtkmodules.vtkRenderingOpenGL2, PySide6
            note('Available CPU cores',physical_cores(),'| Qt',PySide6.__version__,
                 '| Gmsh',gmsh.__version__,'| 3D layer API',hasattr(gmsh.plugin,'setNumbers'))
            if a.gpu:
                run(['windows/build.py','gpu'],log)
                check_dll(GPU_BIN/'libsimple.dll','simple_is_cuda','simple_solve')
                check_dll(GPU_BIN/'libhostcsr.dll','host_csr_count','host_nodal_gather')
                check_dll(GPU_BIN/'librans_a4_adaptive_full32_wall_split.dll','rans_a4_adaptive_set','rans_is_cuda')
                check_dll(GPU_BIN/'libtau11_audit.dll','ahmed11_reciprocal_tau')
                check_dll(GPU_BIN/'libdistance.dll','wall_distances_parallel')
                note('PERF13 native DLL checks passed. No solve was started.')
                return 0
            if not a.check:
                run(['windows/build.py','launcher'],log)
                if a.launcher_only:
                    note('Application launcher ready.')
                    return 0
            exe=mpi_executable()
            cpu_ready=bool(exe and (MPI_BIN/'nodals_mpi.exe').is_file())
            if a.check and not cpu_ready:
                note('CPU MPI worker unavailable. Checking the NVIDIA toolchain instead.')
                import cuda_setup
                arch=cuda_setup.query_gpu(0)
                if not arch:
                    raise RuntimeError('No backend detected. Run Setup-Windows.cmd.')
                cuda_setup.compiler_probe(cuda_setup.build.toolchain(),arch)
                note('CUDA compile and link succeeded. No GPU code was run.')
            else:
                if not exe:
                    raise RuntimeError('Microsoft MPI launcher missing. Run Repair-CPU.cmd to check the runtime and SDK separately.')
                note('Microsoft MPI launcher',exe)
                if not a.check:
                    run(['windows/build.py','cpu'],log)
                if not (MPI_BIN/'nodals_mpi.exe').is_file():
                    raise FileNotFoundError('Missing CPU worker. Run Setup-Windows.cmd.')
                ctypes.WinDLL('msmpi.dll')
                check_dll(MPI_BIN/'libdistance.dll','wall_distances_parallel_mode')
                note('CPU worker and native dependencies present.')
            if a.check:
                env=dict(os.environ,QT_QPA_PLATFORM='offscreen',OPENBLAS_NUM_THREADS='1',
                         PYTHONPATH=os.pathsep.join(str(ROOT/p) for p in ['app','tests/gui','installers','tools','installers/resident/resident']))
                run(['-m','unittest','-v','test_windows_native','test_windows_general','test_windows_cad','test_windows_build','test_windows_re','test_windows_dependencies','test_cpu_mpi.Controls.test_numerical_controls',
                     'test_cpu_mpi.Controls.test_reject_invalid_controls','test_cpu_mpi.MeshContract.test_slip_partition_files',
                     'test_cpu_mpi.MeshContract.test_output_and_live_view_with_synthetic_checkpoint'],log,env)
                note('Menu, setup and synthetic checkpoint checks passed. No solve was started.')
            return 0
        except Exception:
            traceback.print_exc(file=log)
            traceback.print_exc()
            print('Details in',filename)
            return 1


if __name__=='__main__':
    raise SystemExit(main())
