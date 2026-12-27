# NodalS-lite: transient laminar assembled solver (BDF1/BDF2)

Prerequisite: the NodalS PMIS AMG integration patch applied to NodalS_UNIFIED_STAGE1. This update does not rebuild or replace the steady C++ assembly, native coupled linear solver, or PMIS libraries. It adds a separate FP64 OpenMP/CUDA assembly library and minimally extends the Python coupled solver API for the continuity RHS and PCD temporal mass coefficient. `run_unified.py` selects the transient runner from `time_scheme`. Steady cases continue to use the previous path.

## Installation

From the extracted archive:

```sh
export NVCC=/usr/local/cuda-12.2/bin/nvcc CUDA_ARCH=sm_86
CUDA_VISIBLE_DEVICES=1 bash nodals_transient_patch/apply.sh "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
```

The installer verifies the two predecessor source hashes, compiles new libraries in a temporary directory, runs the CPU/GPU quadrature, history and coupled/direct-solve regression tests, then publishes the patch with a backup. `apply.sh ... cpu` is supported if CUDA is unavailable. Subsequent rebuild: `bash BUILD_TRANSIENT.sh both`.

## First pipe test

```sh
cd "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
python3 -u retest_transient.py --backend both --threads 16 --gpu 1 --dt 5 --end-time 50 --scheme bdf2
```

Four runs: coupled SIMPLE and inexact PCD followed by full SIMPLE residual correction, on CPU and GPU using NodalS PMIS/L1 Jacobi. No mesh is regenerated. BDF2 starts with one BDF1 step. An initially stationary fluid is supplied with the previously verified normalized plug inlet trace from t=0+. This is an imposed velocity step, not a prescribed pressure-gradient startup with zero initial flux. The pressure impulse/undershoot at large dt need not represent the exact physical time trace.

`--smoother both` adds symmetric MCGS, `--include-pure-pcd` adds accurate auxiliary PCG, `--scheme bdf1` runs first-order time integration, and `--dt 2.5` gives a finer temporal comparison. `--amg pyamg` retains the independent hierarchy option. The comparison script records the exact run directories, accepted steps, nonlinear and Krylov counts, velocity/pressure differences against the first successful run at the same time, and wall/solve time in `summary.csv`. It continues reporting other runs if one fails, and exits nonzero on failures.

Individual editable cases (retained if already generated; `--force` explicitly regenerates):

```sh
python3 prepare_transient.py --dt 5 --end-time 50 --scheme bdf2
python3 -u run_unified.py cases_unified/laminar_transient_bdf2_dt5_t50_hybrid.case --backend gpu --gpu 1 --amg nodals --amg-smoother l1jacobi
```

Every accepted time level has a checkpoint, history.json/history.csv, and by default VTU and a cumulative flow.pvd file. The checkpoint contains the current velocity and two older accepted velocity fields. Rejection at the Picard or linear limit raises an error and does not advance time history. Restart from these files is intentionally not enabled yet. The physical pressure is never pinned at a natural pressure outlet.

## Numerical formulation

For fixed dt the derivative is alpha*u-h: BDF1 alpha=1/dt and h=u_old/dt; BDF2 alpha=3/(2*dt), h=(2*u_old-u_older/2)/dt. The transient derivative appears in Galerkin momentum, SUPG and PSPG. Both momentum and continuity right-hand sides include the appropriate history contribution. The stabilization uses the same invariant metric and 4/dt^2 term as the existing TGV branch. PCD uses alpha*M_p in F_p, keeping the original Robin inlet and auxiliary outlet restrictions. The native coupled linear solver uses the actual continuity history RHS before Dirichlet elimination. With alpha=0 and invdt=0 the new assembly matches the original affine constant-viscosity NodalS equations; the first workstation run explicitly audits all five inherited steady blocks at nonzero wind and separately checks pressure-shift invariance.

## Validation and scope

Local tests: the independent vector-basis quadrature reference agrees to roundoff, temporal history cancellation holds with SUPG/PSPG, BDF1 and BDF2 march on the small independent 48-tet fixture agrees with direct solves, and the old steady linear and auxiliary-PCG tests still pass. The 15360-tet pipe was recreated locally from the original generator algorithm and marched through 10 steps with direct sparse linear solves; this is an independent reference for the pipe, not an actual PMIS timing benchmark. See LOCAL_TESTS.txt. No local CUDA compiler or compiled original PMIS host library was available; the workstation installer and full run establish those tests. The large pipe's exact mesh connectivity may depend on the Delaunay implementation, so reference values are not a bitwise comparison.

Only laminar, fixed-step BDF1/BDF2, complete assembled coupled FGMRES, strong stationary no-slip, velocity inlets, and natural pressure outlets are enabled. This validation path downloads assembled matrices from the device each Picard iteration. Transient segregated SIMPLE, the fast TGV monolithic AMG backend (including GPU-resident mixed-precision and shared interpolation), LES, adaptive time steps, restart, and rotated/multiport validation are separate next milestones. Do not interpret the assembled transient results as the performance of the TGV fast solver. All new overlay source remains GPL-3.0-or-later; retain inherited Apache/third-party notices.
