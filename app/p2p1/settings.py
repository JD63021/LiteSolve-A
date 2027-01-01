# SPDX-License-Identifier: GPL-3.0-or-later
"""Taylor–Hood RANS. Match PERF10's SIMPLE work per nonlinear update."""

import math
from nodals_gui.unified_core import positive, integer

VMS = {"graddiv": 1.0, "supg": 0.0, "pspg": 0.0}
DEFAULTS = dict(relax=0.8)
CONTROLS = dict(
    momentum_sweeps=2,
    k_sweeps=2,
    tau_sweeps=2,
    pressure_rtol=0.1,
    pressure_maxiter=20,
    momentum_damping=0.8,
    pressure_relaxation=0.3,
    predictor_shift=0.3,
    relaxation=0.5,
    velocity_CI=662.8212512069351,
)


def validate(c):
    if tuple(
        c.get(k)
        for k in (
            "resident_engine",
            "resident_linear",
            "flow_model",
            "time_scheme",
            "backend",
            "wall_normal",
            "turbulence_model",
        )
    ) != ("p2p1", "simple", "rans", "steady", "gpu", "bf3", "ktau_sst"):
        raise ValueError("P2/P1 requires steady GPU SIMPLE, k–τ SST and BF3")
    if (
        c.get("integrated_budget")
        or c.get("mapped_inlet")
        or c.get("quadrature") != "full"
        or c.get("inner") != "fp32"
    ):
        raise ValueError(
            "Use original SST, mesh inlet, full quadrature and FP32 inner solves for P2/P1"
        )
    for key in ("report_every", "checkpoint_every", "vtu_every", "outer_maxiter"):
        c[key] = integer(c[key], key, 1, 1000000)
    for key in ("momentum_sweeps", "k_sweeps", "tau_sweeps", "pressure_maxiter"):
        c[key] = integer(c[key], key, 1, 128)
    for key in (
        "pressure_rtol",
        "global_rtol",
        "outer_rtol",
        "pressure_relaxation",
        "flow_relaxation",
        "momentum_damping",
        "relaxation",
    ):
        c[key] = positive(c[key], key)
        if c[key] > 1 or (key.endswith("_rtol") and c[key] >= 1):
            raise ValueError("Invalid " + key)
    for key in ("velocity_CI", "density", "nu", "tau_floor_s"):
        c[key] = positive(c[key], key)
    if not 1.0e-19 < c["tau_floor_s"] < 1.0e4:
        raise ValueError("Use τ floor between 1e-19 and 1e4 seconds")
    for key in (*VMS, "predictor_shift"):
        c[key] = float(c[key])
        if not math.isfinite(c[key]) or c[key] < 0:
            raise ValueError("Use nonnegative " + key)
    return c


def configure(c, s):
    for k in list(c):
        if k.startswith(
            (
                "fgmres_",
                "pcd_",
                "coupled_",
                "g4",
                "transient_",
                "scalar_",
                "unified_amg",
            )
        ):
            c.pop(k)
    c.update(
        CONTROLS,
        resident_engine="p2p1",
        resident_linear="simple",
        turbulence_model="ktau_sst",
        velocity_space="P2",
        pressure_space="P1",
        inner="fp32",
        quadrature="full",
        tau_floor_s=s["tau_floor_s"],
        checkpoint_every=s.get("checkpoint_every", s["vtu"]),
        stabilization_metric="invariant",
        stabilization_model="bazilevs",
        amg_backend="p2_aggregation",
        amg_refresh="numeric_every_update",
        scalar_execution="fixed_multicolor_gs",
        persistent_flow=True,
        integrated_budget=False,
        wall_production="WF0",
    )
    # This pseudo-time diagonal affects the correction only. A uniform
    # start at several openings can produce indefinite predictor blocks.
    if any(
        sum(b["type"] == role for b in c["boundaries"].values()) > 1
        for role in ("velocity_inlet", "pressure_outlet")
    ):
        c["predictor_shift"] = 3.0
    for k, v in VMS.items():
        c[k] = s.get("p2_" + k, v)
    return validate(c)
