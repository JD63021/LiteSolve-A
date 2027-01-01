# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical P2 + condensed BF3 velocity for LiteSolve-A reports."""

import numpy as np
from .mesh import pairs
from nodals_gui.unified_core import LOCAL


def keys(f):
    a = np.ascontiguousarray(np.sort(f, axis=1), dtype=np.int32)
    return a.view([("a", "i4"), ("b", "i4"), ("c", "i4")]).ravel()


def edge_basis(lam):
    return 4 * np.prod(lam[..., pairs], axis=-1)


class Field:
    def __init__(self, cp):
        self.conn = cp["E2"]
        self.u = cp["u2"]
        self.n = len(cp["X"])
        if (
            self.conn.shape != (len(cp["E"]), 10)
            or not np.array_equal(self.conn[:, :4], cp["E"])
            or not np.isfinite(self.u).all()
        ):
            raise ValueError("Invalid P2 checkpoint")
        f = cp["p2_bf"]
        self.own, self.opp = f[:, :2].astype(np.intp).T
        self.amp = f[:, 2:]
        self.beta, self.yp = cp["p2_beta"], cp["p2_yplus"]
        self.tri = cp["p2_wall_tri"]
        self._edges = None

    def coefficients(self):
        c = np.zeros((len(self.conn), 4, 3))
        c[self.own, self.opp] = self.amp
        return c

    def excess(self, ids):
        t = self.conn[ids]
        return self.u[t[..., 4:]] - 0.5 * (
            self.u[t[..., pairs[:, 0]]] + self.u[t[..., pairs[:, 1]]]
        )

    def edge_values(self, edges):
        # prepare() numbers the unique sorted edges in lexicographic order.
        if self._edges is None:
            e = np.empty((len(self.u) - self.n, 2), np.int32)
            for j, (a, b) in enumerate(pairs):
                e[self.conn[:, 4 + j] - self.n] = self.conn[:, [a, b]]
            self._edges = np.sort(e, axis=1)
        ab = np.sort(edges, axis=-1)
        k = self._edges[:, 0].astype(np.int64) * self.n + self._edges[:, 1]
        ind = np.searchsorted(k, ab[..., 0].astype(np.int64) * self.n + ab[..., 1])
        if (ind >= len(k)).any() or not np.array_equal(self._edges[ind], ab):
            raise ValueError("Missing P2 edge")
        return self.u[self.n + ind]

    def at(self, ids, lam, coef):
        v = self.u[self.conn[ids, :4]]
        return (
            lam @ v
            + edge_basis(lam) @ self.excess(ids)
            + (27 * np.prod(lam[..., LOCAL], axis=-1)) @ coef[ids]
        )

    def wall_values(self, f):
        ref = keys(self.tri)
        order = ref.argsort()
        want = keys(f)
        idx = np.searchsorted(ref[order], want)
        if np.any(idx >= len(ref)) or np.any(ref[order[idx]] != want):
            raise ValueError("Unknown P2 wall triangle")
        i = order[idx]
        which = np.array([4 + np.flatnonzero((pairs != k).all(1)) for k in range(4)])
        mid = self.conn[self.own[i, None], which[self.opp[i]]]
        return self.beta[i], self.yp[i], self.u[mid].mean(1)

    def centroid(self, ids):
        t = self.conn[ids]
        v = -0.125 * self.u[t[:, :4]].sum(1) + 0.25 * self.u[t[:, 4:]].sum(1)
        np.add.at(v, np.searchsorted(ids, self.own), (27 / 64) * self.amp)
        return v


def curvature(lam, g, edge, second):
    """Add the edge departures from linear interpolation and their derivatives."""
    a, b = pairs.T
    grad = 4 * (lam[a, None] * g[:, b] + lam[b, None] * g[:, a])
    vel = edge_basis(lam) @ edge
    jac = edge.transpose(0, 2, 1) @ grad
    visc = np.zeros_like(vel)
    if second:
        cross = g[:, a, :, None] * g[:, b, None, :]
        h = 4 * (cross + cross.transpose(0, 1, 3, 2))
        visc = (
            np.einsum("ek,ekj->ej", np.trace(h, axis1=2, axis2=3), edge)
            + np.einsum("ekij,ekj->ei", h, edge) / 3
        )
    return vel, jac, visc
