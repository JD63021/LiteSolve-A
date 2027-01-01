# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical BR face coefficients from a checkpoint. No solver or CUDA dependency."""

import numpy as np


def vectors(cp):
    X, E = cp["X"], cp["E"]
    f, F, a = cp["br_faces"], cp["br_map"], cp["br_amplitude"]
    if F.shape != E.shape or a.shape != (len(f),) or not np.isfinite(a).all():
        raise ValueError("Invalid BR checkpoint")
    # The normal points out of the first owning cell, independent of
    # whether this is an internal face or an exterior patch.
    first = np.full(len(f), F.size, np.int32)
    np.minimum.at(first, F.ravel(), np.arange(F.size, dtype=np.int32))
    v = np.empty((len(f), 3))
    for start in range(0, len(f), 65536):
        sl = slice(start, start + 65536)
        x, y, z = X[f[sl]].transpose(1, 0, 2)
        n = np.cross(y - x, z - x)
        flip = np.einsum("ij,ij->i", n, X[E.ravel()[first[sl]]] - x) > 0
        n[flip] *= -1
        v[sl] = n * (a[sl] / np.linalg.norm(n, axis=1))[:, None]
    return F, v


def coefficients(cp):
    F, v = vectors(cp)
    return v[F]


def wall_values(cp, faces):
    w = {tuple(f): i for i, f in enumerate(cp["br_wall_tri"])}
    ids = np.array([w[tuple(f)] for f in np.sort(faces, axis=1)], int)
    return cp["br_beta"][ids], cp["br_yplus"][ids]


def cap_pressures(mesh, cp, rho):
    """P0 static pressure and BR flux-weighted total pressure on open caps."""
    from nodals_gui.unified_surface import topology, face_rule

    patches = {key: mesh[key] for key in ("inlet_faces", "outlet_faces", "wall_faces")}
    f, e, j, n, area, labels = topology(cp["X"], cp["E"], patches)
    F, v = vectors(cp)
    p = cp["p_cell"][e]
    u = cp["u"]
    result = []
    for key, ids in labels[:2]:
        b = v[F[e[ids], j[ids]]]
        tri = u[f[ids]]
        flow = energy = 0.0
        for lam, w in face_rule(6):
            vel = lam @ tri + 27 * lam.prod() * b
            q = area[ids] * w * np.einsum("ij,ij->i", vel, n[ids])
            flow += q.sum()
            energy += q @ (p[ids] + 0.5 * np.einsum("ij,ij->i", vel, vel))
        result.append(
            (
                np.average(p[ids], weights=area[ids]),
                flow,
                energy / flow if flow else None,
            )
        )
    a, b = result
    return dict(
        dp_Pa=float(rho * (a[0] - b[0])),
        outlet_flux_error_pct=float(100 * (-b[1] / a[1] - 1)),
        total_dp_Pa=(
            float(rho * (a[2] - b[2]))
            if a[2] is not None and b[2] is not None
            else None
        ),
    )
