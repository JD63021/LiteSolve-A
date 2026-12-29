# SPDX-License-Identifier: GPL-3.0-or-later
"""One GUI child process prepares the mesh and launches the MPI ranks."""
import argparse
from lite_runtime import WINDOWS, build_lock, mpi_executable, run_build
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .settings import physical_cores

HERE = Path(__file__).resolve().parent
LIB = HERE / "build/cpu_mpi"


def ensure_worker():
    LIB.mkdir(parents=True,exist_ok=True)
    with build_lock(LIB / ".build.lock"):
        if WINDOWS:
            run_build("cpu")
            return
        targets = [LIB / "nodals_mpi", LIB / "libdistance.so"]
        latest = max(f.stat().st_mtime_ns for d in ("mpi","src") for f in (HERE/d).iterdir()
                     if f.suffix in (".hpp",".cpp",".inc",".sh"))
        if all(f.is_file() and f.stat().st_mtime_ns >= latest for f in targets):
            return
        print("Building the native MPI worker for this CPU. This can take a minute.", flush=True)
        env = os.environ.copy()
        env.setdefault("NATIVE","1")
        subprocess.run(["bash",str(HERE/"mpi/build.sh")], check=True, cwd=HERE, env=env)


def load_case(path, cores):
    path = Path(path).expanduser().resolve()
    cfg = json.loads(path.read_text())
    required = dict(flow_model="rans", time_scheme="steady", flow_solver="simple",
                    backend="mpi", resident_engine="mpi", wall_normal="bf3",
                    wall_sampling="centroid", initialization="mesh", bf3=True,
                    fixed_iterations=False, allow_linear_miss=False,
                    amg_backend="distributed_sa")
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f"Prepare the steady CPU MPI SIMPLE case again ({key})")
    general=cfg.get('case_kind')=='general_rans'
    if cfg.get("restart_checkpoint") or "inlet_speed" in cfg or general==bool(cfg.get("benchmark_spec")):
        raise ValueError("Use a prepared custom or benchmark mesh and its inlet trace")
    if not 1 <= cores <= physical_cores() or cfg["ranks"] != cores or cfg["cpu_threads"] != cores:
        raise ValueError("CPU allocation changed. Choose the core count and prepare again.")
    for key in ("mesh","output"):
        cfg[key] = str((path.parent / Path(cfg[key]).expanduser()).resolve())
    for bc in cfg["boundaries"].values():
        if bc["type"]=="pressure_outlet" and float(bc.get("pressure_Pa",0))!=0:
            raise ValueError("CPU MPI requires zero outlet traction")
        if bc["type"]=="velocity_inlet":
            if not (math.isclose(bc["k"],cfg["inlet_k"]) and
                    math.isclose(1./bc["omega"],cfg["inlet_tau"])):
                raise ValueError("Change inlet turbulence on the boundary page and prepare again")
    if not cfg.get("global_rtol") or cfg["scalar_solver"]!="fgs-fixed":
        raise ValueError("Use a positive global tolerance and fixed scalar sweeps")
    return cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("--cores",required=True,type=int)
    a=p.parse_args()
    cfg=load_case(a.case,a.cores)
    executable=mpi_executable()
    if not executable:
        if WINDOWS: raise RuntimeError("Microsoft MPI launcher missing. Close LiteSolve-A and run Repair-CPU.cmd in the app folder.")
        raise RuntimeError("MPI launcher missing. Install openmpi-bin and libopenmpi-dev.")
    if WINDOWS:
        os.environ["MPIEXEC"]=executable
        os.environ.setdefault("MPIEXEC_FLAGS","")
    elif "MPIEXEC_FLAGS" not in os.environ:
        version=subprocess.run([executable,"--version"],stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,text=True,timeout=10).stdout.lower()
        if "open mpi" in version or "openrte" in version or "open-mpi" in executable:
            os.environ["MPIEXEC_FLAGS"]="--map-by core --bind-to core"
    print("CPU MPI SIMPLE |",a.cores,"ranks |",executable,os.environ.get("MPIEXEC_FLAGS",""),flush=True)
    sys.path.insert(0,str(HERE/"mpi"))
    from run import run, validate
    validate(cfg)
    ensure_worker()
    _,result=run(cfg)
    if not result["converged"]:
        print("Iteration limit reached. The last checkpoint is available.",flush=True)
        return 3
    return 0


if __name__=="__main__":
    raise SystemExit(main())
