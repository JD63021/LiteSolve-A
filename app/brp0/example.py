# SPDX-License-Identifier: GPL-3.0-or-later
"""Small named-mesh smoke test. Two separated inlets and two pressure outlets."""

import argparse, datetime, itertools
from pathlib import Path
import numpy as np
from nodals_gui.unified_core import LOCAL, write, read, save_raw
from nodals_gui.unified_bridge import prepare
from .runner import main as run


def ports(root, dp, rotation=None):
    """Split each Cartesian brick into six conforming affine tetrahedra."""
    shape = (9, 5, 5)
    pts = np.indices(shape).reshape(3, -1).T
    X = pts.astype(float) / 4
    base = pts[(pts < np.array(shape) - 1).all(1)]
    cube = [
        np.vstack([np.zeros(3, dtype=int), np.eye(3, dtype=int)[list(p)].cumsum(0)])
        for p in itertools.permutations(range(3))
    ]
    E = np.ravel_multi_index(
        (base[:, None, None, :] + cube).reshape(-1, 4, 3).transpose(2, 0, 1), shape
    )
    f, c = np.unique(
        np.sort(E[:, LOCAL].reshape(-1, 3), axis=1), axis=0, return_counts=True
    )
    f = f[c == 1]
    x, y, _ = X[f].mean(1).T
    lo, hi = y < 0.25, y > 0.75
    faces = dict(
        inlet_A=f[(x == 0) & lo],
        inlet_B=f[(x == 0) & hi],
        outlet_A=f[(x == 2) & lo],
        outlet_B=f[(x == 2) & hi],
        wall=f[((x > 0) & (x < 2)) | ~(lo | hi)],
    )
    conditions = dict(
        inlet_A=dict(type="inlet", speed=0.95, k=0.003, omega=1.6),
        inlet_B=dict(type="inlet", speed=1.05, k=0.005, omega=2.3),
        outlet_A=dict(type="outlet", pressure=3.0),
        outlet_B=dict(type="outlet", pressure=3.0 + dp),
        wall=dict(type="wall"),
    )
    settings = dict(
        mode="brp0",
        backend="gpu",
        physics="rans",
        scheme="steady",
        wall="bf3",
        density=1.2,
        nu=1e-4,
        outer=150,
        checkpoint_every=25,
        vtu=100,
        report=10,
    )
    root.mkdir(parents=True)
    write(root / "geometry.json", dict(source="import"))
    save_raw(root / "raw.npz", X if rotation is None else X @ rotation, E, faces)
    write(
        root / "prepare.json",
        dict(
            settings=settings, conditions=conditions, assignments={n: n for n in faces}
        ),
    )
    prepare(root, root)
    return root / "model.case"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--host", action="store_true", help="Replay the same sources on OpenMP"
    )
    p.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Downloads/LiteSolve-A_Unified_results",
    )
    a = p.parse_args()
    root = a.root.resolve() / (
        "br_ports_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    split = []
    for name, dp in [("higher", 0.02), ("lower", -0.02)]:
        case = ports(root / name, dp)
        code = run(
            [str(case), "--gpu", str(a.gpu), "--threads", str(a.threads)]
            + (["--host"] if a.host else [])
        )
        if code:
            return code
        out = next((case.parent / "runs").glob("solution_*"))
        r = read(out / "result.json")
        flow = {k: v["flow_m3_s"] for k, v in r["ports"].items()}
        np.testing.assert_allclose(
            [flow["inlet_A"], flow["inlet_B"], flow["outlet_A"] + flow["outlet_B"]],
            [-0.2375, -0.2625, 0.50],
            atol=1e-9,
            rtol=0.0,
        )
        if max(r["flux"].values()) > 1e-9:
            raise ValueError("Mass balance check failed")
        split.append(flow["outlet_B"])
    if split[0] >= split[1]:
        raise ValueError("Pressure response reversed or absent")
    print("PASS • outlet B at 3.02 and 2.98 Pa", split, "m³/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
