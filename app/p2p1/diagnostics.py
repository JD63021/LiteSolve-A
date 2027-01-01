# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent integrals on the exported fields. No pressure pin or mass fix."""

import numpy as np
from .mesh import pairs


def measure(d, m, c):
    x = m["x"]
    e = m["e"]
    u = d["u"]
    p = d["p"]
    t = d["conn"]
    faces = m["faces"]
    tag = m["tags"]
    area = m["area"]
    mid = m["mid"]
    w = m["w"]
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    mag = np.linalg.norm(area, axis=1)
    normal = area[w] / mag[w, None]
    trace = u[mid].mean(1)
    q = dot(trace, area)
    amp = (-20.0 / 9) * dot(normal, trace[w])[:, None] * normal
    wallQ = q[w] + 0.45 * dot(area[w], amp)
    own = m["owner"][w]
    opp = m["opp"][w]
    # Physical cell centroids with the same normal enrichment as in assembly.
    tw = t[own]
    uc = -0.125 * u[tw[:, :4]].sum(1) + 0.25 * u[tw[:, 4:]].sum(1)
    for a in range(3):
        uc[:, a] += (27.0 / 64) * np.bincount(own, weights=amp[:, a], minlength=len(e))[
            own
        ]
    ut = uc - dot(uc, normal)[:, None] * normal
    speed = np.linalg.norm(ut, axis=1)
    y = 0.25 * dot(normal, x[faces[w, 0]] - x[e[own, opp]])
    nu = c["nu"]
    lo = np.zeros_like(y)
    hi = np.maximum(1e-9, speed + np.sqrt(nu * speed / y))
    for _ in range(48):
        v = 0.5 * (hi + lo)
        up = speed / np.maximum(v, 1.0e-20)
        z = 0.4 * up
        sp = up + np.exp(-2.2) * (
            np.exp(np.minimum(z, 700)) - 1 - z - z * z / 2 - z * z * z / 6
        )
        lower = sp > y * v / nu
        lo[lower] = v[lower]
        hi[~lower] = v[~lower]
    fr = 0.5 * (hi + lo)
    yp = fr * y / nu
    beta = np.where(speed > 1.0e-10, fr * fr / np.maximum(speed, 1.0e-20), nu / y)

    def pressure(k):
        mask = tag == k
        return np.average(p[faces[mask]].mean(1), weights=mag[mask])

    qi = -q[tag == 1].sum()
    qo = q[tag == 2].sum()
    if qi <= 0:
        raise ValueError("expected net inflow at the inlet")
    # P2 vertex basis functions integrate to zero on a facet. Each edge
    # basis integrates to area/3. Include BF3 explicitly on the owning cell.
    cell = np.zeros(len(e))
    for l in range(4):
        corners = [j for j in range(4) if j != l]
        idx = 4 + np.flatnonzero((pairs != l).all(1))
        for first in range(0, len(e), 32768):
            s = slice(first, first + 32768)
            a, b, z = x[e[s][:, corners]].transpose(1, 0, 2)
            A = 0.5 * np.cross(b - a, z - a)
            A[dot(A, x[e[s, l]] - a) > 0] *= -1
            cell[s] += dot(A, u[t[s][:, idx]].mean(1))
    np.add.at(cell, own, 0.45 * dot(area[w], amp))
    out = dict(
        dp=pressure(1) - pressure(2),
        yplus=np.average(yp, weights=mag[w]),
        Qin=qi,
        Qout=qo,
        net_rel=abs(qo - qi) / qi,
        wall_max_raw=abs(q[w]).max(),
        wall_max_corrected=abs(wallQ).max(),
        max_cell_net_flux=abs(cell).max(),
        cell_abs_sum=abs(cell).sum(),
        cell_net_sum=cell.sum(),
    )
    return (
        {k: float(v) for k, v in out.items()},
        np.c_[own, opp, amp],
        np.c_[yp, beta],
        q,
    )
