# SPDX-License-Identifier: GPL-3.0-or-later
"""BR/P0 defaults from the FP32 scaling run."""

DEFAULTS = dict(fg_tol=0.04, fg_cap=18, restart=6, relax=0.85)


def configure(c, s):
    from nodals_gui.unified_core import positive, integer

    if (c["flow_model"], c["time_scheme"], c["backend"], c["wall_normal"]) != (
        "rans",
        "steady",
        "gpu",
        "bf3",
    ):
        raise ValueError(
            "BR/P0 requires steady GPU k–τ SST with the normal face correction"
        )
    cap = integer(s.get("restart", 6), "BR restart", 2, 8)
    limit = integer(s.get("fg_cap", 18), "BR FGMRES limit", cap, 128)
    if limit % cap:
        raise ValueError("BR FGMRES limit must be a multiple of restart length")
    floor = positive(s.get("tau_floor_s", 1e-12), "Minimum τ")
    if not 1.0e-19 < floor < 1.0e4:
        raise ValueError("Minimum τ must be between 1e-19 and 1e4 s")
    multi = any(
        sum(b["type"] == kind for b in c["boundaries"].values()) > 1
        for kind in ("velocity_inlet", "pressure_outlet")
    )
    c.update(
        resident_engine="brp0",
        resident_linear="fgmres",
        turbulence_model="ktau_sst",
        tau_floor_s=floor,
        velocity_space="Bernardi-Raugel",
        pressure_space="P0",
        graddiv=0.1,
        supg=0.2,
        pspg=0.0,
        br_pseudo=1.2,
        br_scalar_relax=0.6,
        br_startup_refresh=5 if multi else 1,
        br_amg_omega=0.32,
        br_amg_sweeps=1,
        br_refresh=integer(
            s.get("br_refresh", 5 if multi else 40), "AMG refresh interval", 1, 1000000
        ),
        checkpoint_every=integer(
            s.get("checkpoint_every", s.get("vtu", 50)),
            "Checkpoint interval",
            1,
            1000000,
        ),
        stabilization_metric="invariant",
        amg_backend="br_aggregation",
        unified_amg_smoother="weighted_jacobi",
        scalar_execution="six_multicolor_gs",
    )
    for k in (
        "inlet_k",
        "inlet_tau",
        "g4b_backend",
        "g4c2",
        "g4d1",
        "g4c_schur",
        "transient_backend",
        "pcd_aux_solver",
        "pcd_aux_rtol",
        "scalar_rtol",
        "scalar_maxiter",
        "coupled_amg_rebuild",
        "coupled_momentum_sweeps",
        "coupled_momentum_damping",
        "relaxation",
        "amg_refresh",
        "compact_segregated",
        "persistent_flow",
    ):
        c.pop(k, None)
    return c
