# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert LiteSolve named patches to affine Bernardi–Raugel/P0 data."""

import numpy as np
from scipy.sparse import csr_matrix
from nodals_gui.unified_core import LOCAL
from nodals_gui.unified_surface import topology, group_arrays


def dot(x, y):
    return np.einsum("...j,...j->...", x, y)


def build_mesh(X, E, groups, cfg):
    used = np.unique(E)
    X = np.asarray(X[used], float)
    E = np.searchsorted(used, E).astype("i")
    m = dict(X=X, E=E)
    parts = {
        t: [] for t in ("velocity_inlet", "pressure_outlet", "wall_function", "slip")
    }
    patches = {}
    for name, group in groups.items():
        typ = cfg["boundaries"][name]["type"]
        prefix = {
            "velocity_inlet": "inlet_patch_",
            "pressure_outlet": "outlet_patch_",
        }.get(typ, "patch_")
        tri = np.searchsorted(used, group).astype("i")
        m[prefix + name] = patches[name] = tri
        parts[typ].append(tri)
    m["inlet_faces"] = np.concatenate(parts["velocity_inlet"])
    m["outlet_faces"] = np.concatenate(parts["pressure_outlet"])
    m["traction_faces"] = m["turbulence_wall_faces"] = np.concatenate(
        parts["wall_function"]
    )
    m["wall_faces"] = np.concatenate(parts["wall_function"] + parts["slip"])
    f, _, _, N, A, labels = topology(X, E, patches)
    u = np.zeros_like(X)
    weight = np.zeros(len(X))
    seed = np.zeros(3)
    for name, ii in labels:
        b = cfg["boundaries"][name]
        if b["type"] != "velocity_inlet":
            continue
        vec = -b["speed_m_s"] * A[ii, None] * N[ii]
        seed += vec.sum(0)
        for j in range(3):
            np.add.at(u, f[ii, j], vec)
            np.add.at(weight, f[ii, j], A[ii])
    sel = weight > 0
    u[sel] /= weight[sel, None]
    init = np.broadcast_to(seed / (weight.sum() / 3), X.shape).copy()
    init[sel] = u[sel]
    m.update(initial_velocity=init, inlet_velocity=u)
    return m


def frames(X, tri, vec):
    """One nodal normal per wall vertex. Each incident face has its own flux constraint."""
    normal = np.zeros_like(X)
    for j in range(3):
        np.add.at(normal, tri[:, j], vec)
    wall = np.unique(tri)
    n = normal[wall]
    lengths = np.linalg.norm(n, axis=1)
    if (lengths == 0).any():
        raise ValueError("Undefined solid boundary normal")
    n /= lengths[:, None]
    axis = np.eye(3)[np.argmin(abs(n), axis=1)]
    a = np.cross(n, axis)
    a /= np.linalg.norm(a, axis=1)[:, None]
    frame = np.tile(np.eye(3), (len(X), 1, 1))
    frame[wall] = np.stack((n, a, np.cross(n, a)), axis=1)
    return frame, wall


def faces(E):
    tri = np.sort(E[:, LOCAL].reshape(-1, 3), axis=1)
    order = np.lexsort(tri.T[::-1])
    sorted_tri = tri[order]
    first = np.r_[True, (sorted_tri[1:] != sorted_tri[:-1]).any(1)]
    if (~first[1:] & ~first[:-1]).any():
        raise ValueError("Nonmanifold face")
    ids = np.empty(len(tri), "i")
    ids[order] = np.cumsum(first, dtype="i") - 1
    external = first & np.r_[first[1:], True]
    sign = np.empty(len(tri), np.int8)
    sign[order] = np.where(first, 1, -1)
    return (
        sorted_tri[first],
        ids.reshape(-1, 4),
        order[first],
        sign.reshape(-1, 4),
        ids[order[external]],
    )


class Mesh:
    def __init__(self, mesh, cfg):
        self.cfg = cfg
        self.xyz = X = np.ascontiguousarray(mesh["X"], float)
        self.E = E = np.ascontiguousarray(mesh["E"], "i")
        self.ne = t = len(E)
        self.nv = v = len(X)
        if (
            E.shape != (t, 4)
            or X.shape != (v, 3)
            or E.min() < 0
            or E.max() >= v
            or not np.isfinite(X).all()
            or not np.all(np.bincount(E.ravel(), minlength=v))
        ):
            raise ValueError("Invalid or unused nodes in prepared mesh")
        f, F, idx, sign, bd = faces(E)
        self.f, self.F, self.sign = f, F, sign
        self.n = n = 3 * v + len(f)
        self.conn = conn = np.column_stack(
            ((3 * E[:, :, None] + np.arange(3)).reshape(t, 12), 3 * v + F)
        ).astype("i")
        lookup = {tuple(row): i for i, row in zip(bd, f[bd])}
        self.patches = {}
        tags = {
            k: []
            for k in ("velocity_inlet", "pressure_outlet", "wall_function", "slip")
        }
        for name, tri in group_arrays(mesh, cfg).items():
            typ = cfg["boundaries"][name]["type"]
            if not len(tri):
                raise ValueError("Empty patch " + name)
            try:
                ii = np.array([lookup.pop(tuple(x)) for x in np.sort(tri, axis=1)], "i")
            except KeyError as err:
                raise ValueError("Duplicate or nonexterior face in " + name) from err
            self.patches[name] = ii
            tags[typ].append(ii)
        if lookup:
            raise ValueError("Unassigned boundary triangles")
        inlet, outlet, wf = [
            np.concatenate(tags[k])
            for k in ("velocity_inlet", "pressure_outlet", "wall_function")
        ]
        self.wall_faces = wf
        self.owner, self.opp = np.divmod(idx[wf], 4)
        self.boundary = bd
        self.closed = closed = np.zeros(len(f), bool)
        closed[np.concatenate(tags["wall_function"] + tags["slip"])] = True
        self.wall_nodes = np.zeros(v, bool)
        self.wall_nodes[f[wf]] = True
        self.inlet = np.zeros(v, bool)
        self.inlet[f[inlet]] = True
        a, b, d = X[f[inlet]].transpose(1, 0, 2)
        self.L = L = float(
            np.sqrt(2 * np.linalg.norm(np.cross(b - a, d - a), axis=1).sum() / np.pi)
        )
        self.U = U = max(
            b["speed_m_s"]
            for b in cfg["boundaries"].values()
            if b["type"] == "velocity_inlet"
        )
        self.rho = rho = cfg["density"]
        self.pref = next(
            b["pressure_Pa"]
            for b in cfg["boundaries"].values()
            if b["type"] == "pressure_outlet"
        )
        if min(L, U, rho, cfg["nu"]) <= 0:
            raise ValueError("Nonpositive fluid or reference scale")
        self.nu = cfg["nu"] / (U * L)
        self.tau_floor = cfg["tau_floor_s"] * U / L
        self.X = x = (X - X.mean(0)) / L
        self.xloc = x[E]
        self.vol = np.linalg.det(self.xloc[:, 1:] - self.xloc[:, :1]) / 6
        if not (self.vol > 0).all():
            raise ValueError("Expected positive, nondegenerate tetrahedra")
        a, b, d = x[f].transpose(1, 0, 2)
        vec = 0.5 * np.cross(b - a, d - a)
        vec[dot(vec, x[E.ravel()[idx]] - a) > 0] *= -1
        self.area = A = np.linalg.norm(vec, axis=1)
        self.normals = N = vec / A[:, None]
        del a, b, d
        frame, solid = frames(x, f[closed], vec[closed])
        self.frame = frame
        self.dirs = np.vstack((frame.reshape(-1, 3), N))
        self.fixed = fixed = np.zeros(n, bool)
        node = fixed[: 3 * v].reshape(-1, 3)
        node[solid, 0] = True
        node[self.inlet] = True
        fixed[3 * v :] = closed
        fixed[3 * v + inlet] = True
        init = np.array(mesh["initial_velocity"], float, copy=True) / U
        init[self.inlet] = mesh["inlet_velocity"][self.inlet] / U
        if init.shape != X.shape or not np.isfinite(init).all():
            raise ValueError("Invalid velocity trace")
        for name, ii in self.patches.items():
            if cfg["boundaries"][name].get("velocity_constraint") == "zero":
                ids = np.unique(f[ii])
                node[ids] = True
                init[ids] = 0.0
        self.up = up = np.zeros(n + t)
        up[: 3 * v] = np.einsum("vij,vj->vi", frame, init).ravel()
        up[3 * solid[~self.inlet[solid]]] = 0
        ksum, tsum, area = np.zeros((3, v))
        self.af = 0.0
        self.load = None
        for name, ii in self.patches.items():
            bc = cfg["boundaries"][name]
            if bc["type"] == "velocity_inlet":
                if min(bc["speed_m_s"], bc["k"], bc["omega"]) <= 0:
                    raise ValueError("Invalid inlet " + name)
                nodes = f[ii].ravel()
                weights = np.repeat(A[ii], 3)
                np.add.at(area, nodes, weights)
                np.add.at(ksum, nodes, weights * bc["k"] / U**2)
                np.add.at(tsum, nodes, weights * U / (L * bc["omega"]))
                target = bc["speed_m_s"] / U
                trace = -dot(init[f[ii]].mean(1), N[ii])
                # Retain benchmark profiles. With uniform normal inlets the
                # single BR mode also resolves shared rim vertices exactly.
                if cfg.get("benchmark_spec"):
                    if "step_profile" in bc:
                        target = np.average(trace, weights=A[ii])
                    if target <= 0 or not np.isclose(
                        np.average(trace, weights=A[ii]), target, rtol=2.0e-5
                    ):
                        raise ValueError("Inconsistent benchmark inlet profile " + name)
                else:
                    up[3 * v + ii] = (trace - target) / 0.45
                self.af += target * A[ii].sum()
            elif bc["type"] == "pressure_outlet":
                p = (bc["pressure_Pa"] - self.pref) / (rho * U**2)
                if not np.isfinite(p):
                    raise ValueError("Invalid outlet pressure " + name)
                if p:
                    if self.load is None:
                        self.load = np.zeros(n)
                    load = self.load
                    for j in range(3):
                        nodes = f[ii, j]
                        np.add.at(
                            load[: 3 * v].reshape(-1, 3),
                            nodes,
                            -p / 3 * np.einsum("ijk,ik->ij", frame[nodes], vec[ii]),
                        )
                    load[3 * v + ii] = -0.45 * p * A[ii]
        self.k = ksum.sum() / area.sum() * np.ones(v)
        self.tau = np.full(v, max(self.tau_floor, tsum.sum() / area.sum()))
        self.k[self.inlet] = ksum[self.inlet] / area[self.inlet]
        self.tau[self.inlet] = tsum[self.inlet] / area[self.inlet]
        # B = minus integrated divergence. Remove solid-face means before
        # eliminating fixed columns, retaining all prescribed inflow in b0.
        vec[closed] = 0.0
        nn = vec[F] * sign[:, :, None]
        grad = (nn - nn.sum(1, keepdims=True)) / 3
        vals = np.empty((t, 16))
        for j in range(4):
            vals[:, 3 * j : 3 * j + 3] = np.einsum(
                "tij,tj->ti", frame[E[:, j]], grad[:, j]
            )
        vals[:, 12:] = -0.45 * sign * A[F]
        self.offset = np.sum(vals * np.where(fixed, up[:n], 0)[conn], axis=1)
        vals[fixed[conn]] = 0.0
        self.bloc = vals
        self.B = csr_matrix(
            (vals.flatten(), conn.flatten(), np.arange(t + 1, dtype="i") * 16),
            shape=(t, n),
        )
        self.B.eliminate_zeros()
        self.B.sort_indices()
        if (np.diff(self.B.indptr) == 0).any():
            raise ValueError("Isolated pressure cell")

    def field(self, up):
        u = (
            np.einsum("vij,vi->vj", self.frame, up[: 3 * self.nv].reshape(-1, 3))
            * self.U
        )
        amp = up[3 * self.nv : self.n].copy() * self.U
        mean = np.empty(len(self.f))
        for a in range(0, len(mean), 65536):
            jj = slice(a, a + 65536)
            mean[jj] = dot(self.normals[jj], u[self.f[jj]].mean(1))
        amp[self.closed] = -mean[self.closed] / 0.45
        q = self.area * self.L**2 * (mean + 0.45 * amp)
        pc = up[self.n :] * self.U**2 + self.pref / self.rho
        return u, amp, q, pc
