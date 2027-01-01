# SPDX-License-Identifier: GPL-3.0-or-later
"""LiteSolve-A P2/P1 steady SST. The GUI always selects the CUDA path."""

import argparse, ctypes as ct, datetime, fcntl, os, re, subprocess, time
from pathlib import Path
import numpy as np
from nodals_gui.unified_core import read, write, integer
from .mesh import prepare, ROOT, ptr, vp
from .settings import validate
from .diagnostics import measure


class Array(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("data", vp), ("bytes", ct.c_size_t)]


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    write(tmp, data)
    tmp.replace(path)


def build(args):
    arch = os.environ.get("ARCH", "sm_86")
    if not re.fullmatch("sm_[0-9]{2,3}[a-z]?", arch):
        raise ValueError("Use ARCH=sm_86 or the target CUDA architecture")
    name = "host_fp32.so" if args.host else f"device_fp32_{arch}.so"
    with (ROOT / ".build.tmp").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        targets = ["setup.so"] + ([] if args.check else [name])
        subprocess.run(["make", "-C", str(ROOT), *targets, "ARCH=" + arch], check=True)
    return ROOT / name


def export(run, c, d, m, it, cp, vtu):
    if (
        any(not np.isfinite(d[key]).all() for key in ("u", "p", "k", "tau", "nut"))
        or min(d["k"].min(), d["tau"].min()) <= 0
    ):
        raise RuntimeError("Nonfinite solution or nonpositive turbulence field")
    info, bf, wall, q = measure(d, m, c)
    rho = c["density"]
    p = d["p"] + m["pref"] / rho
    u = d["u"]
    x = m["x"]
    conn = d["conn"]
    if cp:
        tmp = run / "checkpoint.tmp.npz"
        np.savez(
            tmp,
            X=x,
            E=m["e"],
            it=it,
            u=u[: len(x)],
            u2=u,
            E2=conn,
            p=p,
            k=d["k"],
            tau=d["tau"],
            omega=1 / d["tau"],
            nut=d["nut"],
            p2_bf=bf,
            p2_wall_tri=m["faces"][m["w"]],
            p2_beta=wall[:, 1],
            p2_yplus=wall[:, 0],
        )
        tmp.replace(run / "checkpoint.npz")
    if vtu:
        from nodals_gui.solver_adapter import write_mesh_vtu

        edges = m["edges"]

        def extend(y):
            return np.r_[y, y[edges].mean(1)]

        xyz = np.vstack((x, x[edges].mean(1)))
        cent = np.empty((len(conn), 3))
        for start in range(0, len(cent), 32768):
            sl = slice(start, start + 32768)
            t = conn[sl]
            cent[sl] = -0.125 * u[t[:, :4]].sum(1) + 0.25 * u[t[:, 4:]].sum(1)
        np.add.at(cent, bf[:, 0].astype(int), (27 / 64) * bf[:, 2:])
        target = run / "vtu" / f"flow_{it:07d}.vtu"
        target.parent.mkdir(exist_ok=True)
        tmp = target.with_suffix(".tmp")
        write_mesh_vtu(
            tmp,
            xyz,
            conn,
            quadratic=True,
            point_data=dict(
                U=u,
                k=extend(d["k"]),
                tau=extend(d["tau"]),
                omega=1 / extend(d["tau"]),
                nut=extend(d["nut"]),
                p_Pa=extend(rho * p),
            ),
            cell_data=dict(U_centroid=cent),
        )
        tmp.replace(target)
    ports = {}
    for name, ii in m["patches"].items():
        typ = c["boundaries"][name]["type"]
        if typ in ("velocity_inlet", "pressure_outlet"):
            ports[name] = dict(
                type=typ,
                flow_m3_s=float(q[ii].sum()),
                mass_kg_s=float(rho * q[ii].sum()),
                area_m2=float(np.linalg.norm(m["area"][ii], axis=1).sum()),
            )
    return dict(
        yp=info["yplus"],
        ports=ports,
        dp_Pa=info["dp"] * rho,
        outlet_flux_error_pct=100 * info["net_rel"],
        flux=info,
    )


def solve(run, c, args, lib, d, dims, m):
    n = int(c["outer_maxiter"])
    report, cp, vtu = [
        c[key] for key in ("report_every", "checkpoint_every", "vtu_every")
    ]
    d["history"] = h = np.zeros((n, 8))
    desc = (Array * len(d))()
    for i, (key, a) in enumerate(d.items()):
        if not a.flags.c_contiguous:
            raise ValueError("Noncontiguous " + key)
        desc[i] = Array(key.encode(), ptr(a), a.nbytes)
    params = np.array(
        [
            c[k]
            for k in "nu graddiv supg pspg velocity_CI predictor_shift momentum_damping pressure_relaxation flow_relaxation relaxation pressure_rtol tau_floor_s".split()
        ],
        float,
    )
    timing = np.zeros(5)
    msg = ct.create_string_buffer(512)
    history = []
    errors = []
    # Scale weak continuity by the integrated P1 inlet load. The initial
    # divergence alone is often zero on straight pipes.
    inlet = m["tags"] == 1
    tri = m["faces"][inlet]
    vel = d["u"][tri]
    un = np.einsum("fij,fj->fi", vel, m["area"][inlet])
    load = np.bincount(tri.ravel(), weights=((un + un.sum(1)[:, None]) / 12).ravel())
    if not load.sum() < 0:
        raise ValueError("Prescribed inlet trace must have positive inflow")
    scale = np.linalg.norm(load)

    def residuals(mom, cont):
        return float(mom / max(h[0, 0], 1.0e-30)), float(cont / max(scale, h[0, 1]))

    def settled(r, rm, rc):
        return max(r[2], r[3]) <= c["outer_rtol"] and max(rm, rc) <= c["global_rtol"]

    @ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int)
    def monitor(i, save):
        try:
            if save:
                export(run, c, d, m, i, i % cp == 0, i % vtu == 0)
                return 0
            r = h[i - 1]
            rm, rc = residuals(*r[:2])
            if i == 1 or i == n or i % report == 0:
                history.append(
                    dict(
                        it=i,
                        nonlinear_mom=rm,
                        nonlinear_cont=rc,
                        p2_k=float(r[2]),
                        p2_tau=float(r[3]),
                        pcg=int(r[4]),
                        pressure_rel=float(r[5]),
                    )
                )
                atomic(run / "history.json", history)
                print(
                    f'{i:6} mom {rm:.3e} cont {rc:.3e} k {r[2]:.3e} tau {r[3]:.3e} PCG {int(r[4])} rel {r[5]:.3e} misses {int((h[:i,5]>c["pressure_rtol"]).sum())}',
                    flush=True,
                )
                return int(
                    i > 1
                    and settled(r, rm, rc)
                    and not c.get("fixed_iterations", False)
                )
            return 0
        except BaseException as exc:
            errors.append(exc)
            return -1

    rc = lib.solve(
        desc,
        len(desc),
        args.gpu,
        n,
        ptr(dims),
        ptr(params),
        ptr(timing),
        msg,
        report,
        cp,
        vtu,
        monitor,
    )
    if errors:
        raise errors[0]
    if rc:
        raise RuntimeError(msg.value.decode())
    seconds, nbytes, mom, cont, it = timing.tolist()
    it = int(it)
    h = h[:it]
    if not np.isfinite(h).all() or not np.isfinite(timing).all():
        raise RuntimeError("Invalid final diagnostics")
    rm, rc = residuals(mom, cont)
    misses = int((h[:, 5] > c["pressure_rtol"]).sum())
    results = export(run, c, d, m, it, True, True)
    passed = bool(
        settled(h[-1], rm, rc)
        and not misses
        and results["flux"]["net_rel"] <= c["global_rtol"]
    )
    results.update(
        converged=passed,
        residual_audit_ok=passed,
        resident_engine="p2p1",
        resident_linear="simple",
        device=msg.value.decode(),
        execution=c["p2_execution"],
        field_precision="FP64 fields / FP32 inner",
        total_pcg=int(h[:, 4].sum()),
        steps=it,
        tets=int(dims[0]),
        nodes=int(dims[2]),
        P2_nodes=int(dims[1]),
        mean_pcg=float(h[:, 4].mean()),
        pressure_misses=misses,
        linear_misses=misses,
        max_pressure_rtol=float(h[:, 5].max()),
        final_mom_rtol=rm,
        final_cont_rtol=rc,
        k_change=float(h[-1, 2]),
        tau_change=float(h[-1, 3]),
        final_k_limited=int(h[-1, 6]),
        final_tau_floor=int(h[-1, 7]),
        loop_seconds=seconds,
        mean_ms=1e3 * seconds / it,
        miups=float(dims[0]) * it / (1e6 * seconds),
        buffer_MiB=nbytes / 2**20,
        bytes_per_tet=nbytes / int(dims[0]),
    )
    atomic(run / "result.json", results)
    print(
        f'{msg.value.decode()}   {results["miups"]:.3f} MIUPS including monitoring and intermediate output   {results["buffer_MiB"]:.1f} MiB',
        flush=True,
    )
    print(
        f"Final recheck at {it}   mom {rm:.3e}   cont {rc:.3e}   pressure misses {misses}   converged {passed}",
        flush=True,
    )
    print("Flux", results["flux"], "Ports", results["ports"], flush=True)
    return 0 if passed else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Build and validate the host mesh and solver setup only",
    )
    parser.add_argument(
        "--host", action="store_true", help="Explicit OpenMP kernel replay for testing"
    )
    args = parser.parse_args(argv)
    c = validate(read(args.case))
    for key in ("mesh", "output"):
        c[key] = str((args.case.resolve().parent / c[key]).resolve())
    threads = integer(
        args.threads if args.threads is not None else c["cpu_threads"],
        "threads",
        1,
        256,
    )
    os.environ["OMP_NUM_THREADS"] = str(threads)
    if args.gpu < 0:
        raise ValueError("Invalid GPU number")
    c.update(
        cpu_threads=threads,
        gpu=args.gpu,
        p2_execution="host_replay" if args.host else "cuda",
    )
    run = None
    if not args.check:
        path = Path(c["output"])
        run = path.with_name(
            path.name
            + "_p2p1_simple_"
            + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        run.mkdir(parents=True)
        print("OUTPUT", run, flush=True)
        write(run / "case.json", c)
    try:
        so = build(args)
        d, dims, m = prepare(c)
        print(
            "P2/P1",
            (
                "setup only"
                if args.check
                else "OpenMP replay" if args.host else f"CUDA GPU {args.gpu}"
            ),
            "tets, P2, P1",
            *dims[:3],
            "AMG",
            *dims[14::2],
            flush=True,
        )
        print(
            "VMS grad-div/SUPG/PSPG",
            c["graddiv"],
            c["supg"],
            c["pspg"],
            "sweeps u/k/τ",
            *dims[9:12],
            "PCG rtol/cap",
            c["pressure_rtol"],
            c["pressure_maxiter"],
            "predictor shift",
            c["predictor_shift"],
            flush=True,
        )
        if args.check:
            return 0
        return solve(run, c, args, ct.CDLL(str(so)), d, dims, m)
    except BaseException as exc:
        if run:
            atomic(
                run / "failure.json",
                dict(converged=False, error=str(exc) or type(exc).__name__),
            )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
