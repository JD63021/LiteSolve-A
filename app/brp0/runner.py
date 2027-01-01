# SPDX-License-Identifier: GPL-3.0-or-later
"""LiteSolve-A entry point. GPU by default, explicit OpenMP replay for testing."""

import argparse, ctypes as ct, datetime, os, re, subprocess, time, fcntl
from pathlib import Path
from .driver import ROOT, Pool, setup, hierarchy, ptr, I
from .mesh import Mesh
import numpy as np
from nodals_gui.unified_core import read, write, positive, integer


def atomic(path, data):
    temp = path.with_suffix(".tmp")
    write(temp, data)
    temp.replace(path)


def build(args):
    arch = os.environ.get("ARCH", "sm_86")
    if not re.fullmatch(r"sm_[0-9]{2,3}[a-z]?", arch):
        raise ValueError("Use ARCH=sm_86 or the target CUDA architecture")
    name = "host.so" if args.host else f"device_{arch}.so"
    with (ROOT / ".build.tmp").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            ["make", "-s", "-C", str(ROOT), "setup.so", name, "ARCH=" + arch],
            check=True,
        )


def options(cfg, args):
    if (
        cfg.get("resident_engine"),
        cfg.get("flow_model"),
        cfg.get("time_scheme"),
        cfg.get("backend"),
        cfg.get("wall_normal"),
    ) != ("brp0", "rans", "steady", "gpu", "bf3"):
        raise ValueError("Expected a prepared BR/P0 steady GPU RANS case")

    def limit(k, lo=1, hi=1000000):
        return integer(cfg[k], k, lo, hi)

    def frac(k):
        x = positive(cfg[k], k)
        if x > 1:
            raise ValueError("Expected at most one for " + k)
        return x

    for k in ("report_every", "checkpoint_every", "vtu_every", "br_refresh"):
        limit(k)
    args.cap = limit("fgmres_restart", 2, 8)
    n = limit("fgmres_maxiter", args.cap, 128)
    if n % args.cap:
        raise ValueError("BR FGMRES cap must be divisible by restart")
    args.restarts = n // args.cap - 1
    args.smooth = limit("br_amg_sweeps", 1, 16)
    args.omega = frac("br_amg_omega")
    args.project = True
    args.audit64 = False
    if cfg["pspg"] != 0 or cfg["coupled_amg_cycles"] != 1:
        raise ValueError(
            "BR/P0 requires PSPG off and one AMG cycle per inner iteration"
        )
    for k in ("graddiv", "supg", "br_pseudo"):
        if not np.isfinite(cfg[k]) or cfg[k] < 0:
            raise ValueError("Expected a nonnegative number for " + k)
    for k in ("tau_floor_s", "density", "nu"):
        positive(cfg[k], k)
    frac("global_rtol")
    return dict(
        startup=limit("br_startup_refresh"),
        steps=limit("outer_maxiter"),
        inner_tol=frac("fgmres_rtol"),
        rtol=frac("outer_rtol"),
        flow_relax=frac("flow_relaxation"),
        scalar_relax=frac("br_scalar_relax"),
        pseudo=cfg["br_pseudo"],
        gd=cfg["graddiv"],
        streamline=cfg["supg"],
        amg_coarse=96,
    )


def project_nodes(m, values):
    w = np.repeat(m.vol, 4)
    return np.bincount(m.E.ravel(), weights=w * np.repeat(values, 4)) / np.bincount(
        m.E.ravel(), weights=w
    )


def export(run, m, p, pool, it, write_cp, write_vtu):
    up = pool.fetch(p.s.u, m.n + m.ne)
    k = pool.fetch(p.s.k, m.nv) * m.U**2
    tau = pool.fetch(p.s.tau, m.nv) * m.L / m.U
    nut = pool.fetch(p.s.tmp, m.ne, pool.R).astype(float) * m.L * m.U
    wall = pool.fetch(p.s.wall, p.m.nw * 4).reshape(-1, 4)
    if (
        not all(np.isfinite(x).all() for x in (up, k, tau, nut, wall))
        or min(k.min(), tau.min()) <= 0
    ):
        raise ValueError("Nonfinite flow field or nonpositive k or τ")
    u, amp, q, pc = m.field(up)
    if write_cp:
        tmp = run / "checkpoint.tmp.npz"
        np.savez(
            tmp,
            X=m.xyz,
            E=m.E,
            it=it,
            u=u,
            k=k,
            tau=tau,
            omega=1 / tau,
            nut=project_nodes(m, nut),
            nut_cell=nut,
            p=project_nodes(m, pc),
            p_cell=pc,
            br_faces=m.f,
            br_map=m.F,
            br_amplitude=amp,
            br_wall_tri=m.f[m.wall_faces],
            br_beta=wall[:, 1] * m.U,
            br_yplus=wall[:, 0],
        )
        tmp.replace(run / "checkpoint.npz")
    if write_vtu:
        from nodals_gui.solver_adapter import write_mesh_vtu

        mid = u[m.E].mean(1)
        for j in range(4):
            ids = m.F[:, j]
            mid += (27 / 64) * amp[ids, None] * m.normals[ids]
        (run / "vtu").mkdir(exist_ok=True)
        write_mesh_vtu(
            run / "vtu" / f"flow_{it:07d}.vtu",
            m.xyz,
            m.E,
            point_data=dict(U=u, k=k, tau=tau, omega=1 / tau),
            cell_data=dict(
                p_Pa=pc * m.rho, U_centroid=mid, nut=nut, br_normal_modes=amp[m.F]
            ),
        )
    fluxes = q[m.F] * m.sign
    imbalance = fluxes.sum(1)
    ports = {}
    for name, ii in m.patches.items():
        typ = m.cfg["boundaries"][name]["type"]
        if typ in ("velocity_inlet", "pressure_outlet"):
            ports[name] = dict(
                type=typ,
                flow_m3_s=float(q[ii].sum()),
                mass_kg_s=float(m.rho * q[ii].sum()),
                area_m2=float(m.L**2 * m.area[ii].sum()),
            )
    scale = m.af * m.U * m.L**2
    flux = dict(
        net_rel=float(abs(q[m.boundary].sum()) / scale),
        cell_max_rel_Q=float(abs(imbalance).max() / scale),
        cell_l2_rel_Q=float(np.linalg.norm(imbalance) / scale),
        wall_max_rel_Q=float(abs(q[m.closed]).max() / scale),
    )
    return dict(
        yp=float(np.average(wall[:, 0], weights=m.area[m.wall_faces])),
        ports=ports,
        flux=flux,
        outlet_flux_error_pct=float(100 * flux["net_rel"]),
    )


def solve(cfg, c, args, m, pool, run):
    start = time.perf_counter()
    p, off = setup(m, c, pool, args)
    amg = hierarchy(m, c, p, pool)
    # Device buffers own the assembly data. Keep only geometry and maps
    # needed by field export, even when the run has frequent checkpoints.
    del m.B, m.bloc, m.conn, m.xloc, m.dirs, m.offset, m.load, m.up
    print(
        pool.label,
        "BR/P0",
        m.ne,
        "tets",
        m.n + m.ne,
        "velocity + pressure DOFs",
        "AMG levels",
        [i[0] for i in amg["levels"]],
        flush=True,
    )
    stats = np.zeros((p.steps + 1, 8))
    info = np.zeros(9 + 3 * p.steps)
    report, cp, vtu = [
        int(cfg[k]) for k in ("report_every", "checkpoint_every", "vtu_every")
    ]
    history = []
    errors = []

    def publish(i):
        r = stats[i]
        history.append(
            dict(
                it=i,
                nonlinear_mom=float(r[0]),
                nonlinear_cont=float(r[1] / m.af),
                br_k=float(r[2]),
                br_tau=float(r[3]),
            )
        )
        atomic(run / "history.json", history)
        print(
            f"{i:5d} mom {r[0]:.3e} k {r[2]:.3e} tau {r[3]:.3e} cont {r[1]/m.af:.3e}",
            flush=True,
        )

    @ct.CFUNCTYPE(I, I)
    def progress(i):
        try:
            if i % report == 0:
                publish(i)
            if i % cp == 0 or i % vtu == 0:
                export(run, m, p, pool, i, i % cp == 0, i % vtu == 0)
            return 0
        except BaseException as exc:
            errors.append(exc)
            return 1

    code = pool.lib.solve(
        ct.byref(p),
        I(len(off) - 1),
        ptr(off),
        I(cfg["br_refresh"]),
        I(report),
        ptr(stats),
        ptr(info),
        I(cp),
        I(vtu),
        progress,
    )
    if errors:
        raise errors[0]
    pool.check(code)
    it = int(info[2])
    publish(it)
    results = export(run, m, p, pool, it, True, True)
    r = stats[it]
    misses = int((stats[:it, 5] > p.inner).sum())
    mass = max(results["flux"].values())
    # The linear cap is strict even when the nonlinear monitors have settled.
    passed = bool(
        info[4]
        and max(r[0], r[2], r[3]) < p.tol
        and mass < min(1e-8, cfg["global_rtol"])
        and not misses
    )
    ms = info[7] / it
    results.update(
        converged=passed,
        residual_audit_ok=passed,
        resident_engine="brp0",
        resident_linear="fgmres",
        device=pool.label,
        field_precision="FP64 fields / FP32 Krylov",
        steps=it,
        tets=m.ne,
        nodes=m.nv,
        total_fgmres=int(stats[:it, 4].sum()),
        mean_inner=float(stats[:it, 4].mean()),
        max_linear_relative=float(stats[:it, 5].max()),
        linear_misses=misses,
        projection_cycles=int(info[4]),
        final_mom_rtol=float(r[0]),
        final_cont_rtol=float(r[1] / m.af),
        seconds=time.perf_counter() - start,
        mean_ms=ms,
        miups=m.ne / (1000 * ms),
        bytes_per_tet=pool.high / m.ne,
        amg=amg,
    )
    atomic(run / "result.json", results)
    if misses:
        print(
            "Linear misses at updates",
            (np.flatnonzero(stats[:it, 5] > p.inner) + 1)[:20].tolist(),
            flush=True,
        )
    print(
        "Converged",
        passed,
        "linear misses",
        misses,
        "projection cycles",
        int(info[4]),
        "flux",
        results["flux"],
        "ports",
        results["ports"],
        flush=True,
    )
    return 0 if passed else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--check", action="store_true", help="Validate mesh and BCs without CUDA"
    )
    parser.add_argument(
        "--host",
        action="store_true",
        help="Explicit OpenMP kernel replay for verification",
    )
    args = parser.parse_args(argv)
    case = args.case.resolve()
    cfg = read(case)
    for k in ("output", "mesh"):
        cfg[k] = str((case.parent / cfg[k]).resolve())
    args.threads = integer(
        args.threads if args.threads is not None else cfg["cpu_threads"],
        "threads",
        1,
        256,
    )
    if args.gpu < 0:
        raise ValueError("Invalid GPU index")
    c = options(cfg, args)
    with np.load(cfg["mesh"], allow_pickle=False) as raw:
        m = Mesh(raw, cfg)
    if args.check:
        print("BR/P0 mesh and BC check passed", m.ne, "tetrahedra", list(m.patches))
        return 0
    out = Path(cfg["output"])
    run = out.with_name(
        out.name
        + "_brp0_fgmres_"
        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    run.mkdir(parents=True)
    print("OUTPUT", run, flush=True)
    cfg.update(
        br_execution="host_replay" if args.host else "cuda",
        gpu=args.gpu,
        cpu_threads=args.threads,
    )
    write(run / "case.json", cfg)
    try:
        build(args)
        pool = Pool(args)
        try:
            return solve(cfg, c, args, m, pool, run)
        finally:
            pool.clear()
    except BaseException as exc:
        atomic(
            run / "failure.json",
            dict(converged=False, error=str(exc) or type(exc).__name__),
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
