# SPDX-License-Identifier: GPL-3.0-or-later
import ctypes as ct
import os
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from .wall_distance import evaluate
from .faces import exterior, classify

ROOT = Path(__file__).resolve().parent
pairs = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
vp = ct.c_void_p


def ptr(a):
    return a.ctypes.data_as(vp)


def row(d, name, A):
    A.sort_indices()
    if A.nnz >= 2**31:
        raise ValueError("32-bit CSR limit exceeded")
    d[name + "row"] = np.ascontiguousarray(A.indptr, np.int32)
    d[name + "col"] = np.ascontiguousarray(A.indices, np.int32)


def colors(lib, d, A, key, offset):
    c = np.zeros(A.shape[0], "i")
    n = lib.color(len(c), ptr(A.indptr), ptr(A.indices), ptr(c))
    if n < 1:
        raise ValueError("invalid graph colouring")
    d[key] = np.argsort(c, kind="stable").astype("i")
    d[offset] = np.r_[0, np.cumsum(np.bincount(c))].astype("i")
    return n


def hierarchy(lib, d, B):
    # Use the P1 Laplacian for strength only. Actual Galerkin values are
    # refreshed from the complete block Schur operator on every device step.
    A = (B.T @ B).tocsr()
    A.data[:] = True
    n = A.shape[0]
    e = d["conn"][:, :4]
    g = d["geo"][:, :12].reshape(-1, 4, 3).astype(float)
    K = (g @ g.transpose(0, 2, 1)) * d["geo"][:, 12, None, None]
    F = csr_matrix(
        (K.ravel(), (np.repeat(e, 4, axis=1).ravel(), np.tile(e, (1, 4)).ravel())),
        shape=(n, n),
    )
    dims = []
    for level in range(20):
        name = "L" + str(level)
        row(d, name, A)
        dims.extend([n, A.nnz])
        if n <= 96:
            return dims
        labels = np.empty(n, "i")
        work = np.empty(n, float)
        F.sort_indices()
        nc = lib.aggregates(
            n,
            ptr(F.indptr),
            ptr(F.indices),
            ptr(F.data),
            ct.c_double(0.25),
            ptr(labels),
            ptr(work),
        )
        if not 0 < nc < n:
            raise ValueError("pressure graph cannot be coarsened")
        d[name + "g"] = labels
        d[name + "off"] = np.r_[0, np.cumsum(np.bincount(labels))].astype("i")
        d[name + "list"] = np.argsort(labels, kind="stable").astype("i")
        P = csr_matrix(
            (np.ones(n, bool), labels, np.arange(n + 1, dtype="i")), shape=(n, nc)
        )
        F = (P.T @ F @ P).tocsr()
        A = (P.T @ A @ P).tocsr()
        n = nc
    raise ValueError("too many AMG levels")


def wall_mass():
    # Exact degree-four P2 triangle mass for the trace Robin term.
    M = np.zeros((4, 10, 10))
    for l in range(4):
        for v, w in [
            (0.445948490915965, 0.223381589678011),
            (0.091576213509771, 0.109951743655322),
        ]:
            for j in range(3):
                z = np.full(3, v)
                z[j] = 1 - 2 * v
                L = np.insert(z, l, 0)
                b = np.r_[L * (2 * L - 1), 4 * np.prod(L[pairs], axis=1)]
                M[l] += w * np.outer(b, b)
    return M.astype("f")


def prepare(c):
    lib = ct.CDLL(str(ROOT / "setup.so"))

    def stage(t):
        print(t, flush=True)

    with np.load(ROOT / c["mesh"], allow_pickle=False) as mesh:
        x = np.array(mesh["X"], dtype=float, order="C")
        e = np.array(mesh["E"], dtype="i", order="C")
        n = len(x)
        ne = len(e)
        if (
            e.shape != (ne, 4)
            or x.shape != (n, 3)
            or e.min() < 0
            or e.max() >= n
            or not np.isfinite(x).all()
            or ne >= 2**31 // 27
        ):
            raise ValueError("invalid mesh")
        det = np.linalg.det(x[e[:, 1:]] - x[e[:, :1]])
        if not np.all(np.isfinite(det)) or np.any(det == 0):
            raise ValueError("degenerate tet")
        if np.any(det < 0):
            raise ValueError("Reprepare mesh with positive tet orientation")
        faces, owner, opp = exterior(e)
        tags, patches = classify(mesh, faces, x, c)
        inlet = np.zeros(n, "i")
        inlet[faces[tags == 1]] = 1
        u = np.array(mesh["initial_velocity"], float)
        u[inlet > 0] = mesh["inlet_velocity"][inlet > 0]
        if u.shape != (n, 3) or not np.isfinite(u).all():
            raise ValueError("invalid velocities")
    edges, inv = np.unique(
        np.sort(e[:, pairs].reshape(-1, 2), axis=1), axis=0, return_inverse=True
    )
    conn = np.ascontiguousarray(np.c_[e, n + inv.reshape(-1, 6)], "i")
    u = np.vstack([u, u[edges].mean(1)])
    nv = len(u)
    a, b, r = x[faces].transpose(1, 0, 2)
    area = 0.5 * np.cross(b - a, r - a)
    area[np.sum((x[e[owner, opp]] - a) * area, axis=1) > 0] *= -1
    idx = np.array([np.where((pairs != k).all(1))[0] + 4 for k in range(4)])
    mid = conn[owner[:, None], idx[opp]]
    fixed = np.zeros(nv, "i")
    fixed[:n] = inlet
    fixed[mid[tags == 1]] = 1
    pref = next(
        float(b["pressure_Pa"])
        for b in c["boundaries"].values()
        if b["type"] == "pressure_outlet"
    )
    if not np.isfinite(pref):
        raise ValueError("Invalid outlet pressure")
    traction = None
    ks, ts, weight = np.zeros((3, n))
    for name, ii in patches.items():
        bc = c["boundaries"][name]
        if bc.get("velocity_constraint") == "zero":
            ids = np.r_[faces[ii].ravel(), mid[ii].ravel()]
            fixed[ids] = 1
            u[ids] = 0
        if bc["type"] == "pressure_outlet":
            dp = (float(bc["pressure_Pa"]) - pref) / c["density"]
            if not np.isfinite(dp):
                raise ValueError("Invalid outlet pressure")
            if dp:
                # The integral of a quadratic vertex basis vanishes on a triangle.
                if traction is None:
                    traction = np.zeros_like(u)
                for j in range(3):
                    np.add.at(traction, mid[ii, j], -dp * area[ii] / 3)
        if bc["type"] == "velocity_inlet":
            k, om = float(bc["k"]), float(bc["omega"])
            if min(k, om) <= 0 or not np.isfinite(k + om):
                raise ValueError("Invalid inlet turbulence")
            ids = faces[ii].ravel()
            wt = np.repeat(np.linalg.norm(area[ii], axis=1), 3)
            np.add.at(weight, ids, wt)
            np.add.at(ks, ids, k * wt)
            np.add.at(ts, ids, wt / om)

    def initial(vals):
        return np.divide(
            vals, weight, out=np.full(n, vals.sum() / weight.sum()), where=weight > 0
        )

    kin = initial(ks)
    tin = np.maximum(initial(ts), c["tau_floor_s"])
    P = np.tile(np.eye(3), (nv, 1, 1))
    for i in np.flatnonzero(tags == 4):
        normal = area[i] / np.linalg.norm(area[i])
        for j in np.r_[faces[i], mid[i]]:
            v = P[j] @ normal
            if v @ v > 1e-18:
                P[j] -= np.outer(v, v) / (v @ v)
    P[np.abs(P) < 1.0e-13] = 0.0
    projected = np.einsum("nij,nj->ni", P, u)
    if np.max(abs(projected[fixed == 1] - u[fixed == 1])) > 1.0e-10:
        raise ValueError("inlet conflicts with symmetry")
    w = np.where(tags == 0)[0]
    w = w[np.lexsort((opp[w], owner[w]))]
    wf = faces[w]
    wall = np.zeros(n, "i")
    wall[wf] = 1
    off = np.r_[0, np.cumsum(np.bincount(owner[w], minlength=ne))].astype("i")
    op = opp[w].astype("i")
    stage("Preparing wall distances and boundary conditions")
    nt, nz = ne, 1
    dist, _, _ = evaluate(
        x,
        e[:nt],
        wf[: off[nt]],
        np.diff(off[: nt + 1]),
        light=False,
        packed=False,
        threads=int(os.environ.get("OMP_NUM_THREADS", 4)),
    )
    d = dict(
        conn=conn,
        off=off,
        wall=wall,
        inlet=inlet,
        fixed=fixed,
        geo=np.zeros((ne, 24), "f"),
        face=np.zeros((len(w), 9), "f"),
        rule=np.zeros((70, 5), "f"),
        dist=np.tile(np.ascontiguousarray(dist[:, :24], "f"), (nz, 1)),
        mass=wall_mass(),
        P=np.ascontiguousarray(P, dtype="f"),
        u=np.ascontiguousarray(projected),
        p=np.zeros(n),
        k=kin,
        tau=tin,
        nut=np.zeros(n),
    )

    if traction is not None:
        d["traction"] = traction

    def inc(ids, N):
        m = ids.shape[1]
        return csr_matrix(
            (np.ones(m * ne, bool), ids.ravel(), np.arange(ne + 1, dtype="i") * m),
            shape=(ne, N),
        )

    stage("Building P2 block graph and pressure coupling")
    V = inc(conn, nv)
    Q = inc(e, n)
    A = (V.T @ V).tocsr()
    B = (V.T @ Q).tocsr()
    C = (Q.T @ Q).tocsr()
    for key, z in [("A", A), ("B", B), ("C", C)]:
        row(d, key, z)
    if np.any(np.diff(A.indptr) == 0):
        raise ValueError("unused node")
    T = csr_matrix(
        (np.arange(B.nnz, dtype="i"), B.indices, B.indptr), shape=B.shape
    ).T.tocsr()
    row(d, "T", T)
    d["perm"] = T.data
    del V, Q, T
    stage("Colouring GS sweeps and assembling the static operator")
    nvc = colors(lib, d, A, "order", "vc")
    nsc = colors(lib, d, C, "scalarorder", "sc")
    d["B0"] = np.zeros((B.nnz, 3), float)
    br = (vp * 2)(ptr(d["Brow"]), ptr(d["Bcol"]))
    if lib.geometry_table(
        ne,
        ptr(x),
        ptr(conn),
        ptr(off),
        ptr(op),
        ptr(d["geo"]),
        ptr(d["face"]),
        ptr(d["rule"]),
        br,
        ptr(d["B0"]),
    ):
        raise ValueError("affine geometry")
    stage("Building the pressure AMG hierarchy")
    levels = hierarchy(lib, d, B)
    dims = np.array(
        [
            ne,
            nv,
            n,
            A.nnz,
            B.nnz,
            C.nnz,
            len(w),
            nvc,
            nsc,
            c["momentum_sweeps"],
            c["k_sweeps"],
            c["tau_sweeps"],
            c["pressure_maxiter"],
            len(levels) // 2,
        ]
        + levels,
        "i",
    )
    return (
        d,
        dims,
        dict(
            x=x,
            e=e,
            edges=edges,
            patches=patches,
            pref=pref,
            faces=faces,
            area=area,
            tags=tags,
            mid=mid,
            w=w,
            opp=opp,
            owner=owner,
        ),
    )
