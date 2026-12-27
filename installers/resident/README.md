# LiteSolve-A Unified M4 — resident PERF10 candidate

This GPL-3-or-later overlay adds two explicitly selectable steady GPU BF3 centroid k–tau RANS modes to the existing Guided and Expert workflows. All previous assembled, DCC, fast transient and Adaptive implementations remain available. It imports the actual pinned PERF10 source from `JD63021/NodalS` commit `19353e263bfb1c95a68335bc79fbb52c711146a5` into a separate detached Git worktree; original source license notices remain there. No existing numerical library is replaced.

## Supported initial scope

- BF3, centroid Spalding, k–tau SST, steady GPU, fresh start. Two audited SIMPLE bootstrap cycles (as in PERF10), then resident production. Select `GPU resident PERF10 SIMPLE` or `GPU resident PERF10 FGMRES + SIMPLE`.
- Original interior FP32 local arithmetic, FP64 global matrices/accumulation; two momentum MCGS sweeps, two scalar sweeps each, pressure PCG relative tolerance 0.1/cap 20, pressure PMIS fine refresh and rebuild interval 50. Segregated pressure relaxation and momentum damping inherit the case controls. The coupled preconditioner uses full, unrelaxed corrections from zero. AMG smoother follows the GUI selection.
- Named physical wall groups, prespecified node-wise inlet velocities. All outlet natural traction targets must be zero, and all inlets must have the same turbulence k and omega. Separate inlet velocities are allowed by the input contract. Arbitrary multiport CFD remains to be tested in this backend. Nonzero outlet traction, independent inlet turbulence, DCC, CPU, PCD, transient and adaptive are not supported by the new resident route; choose the existing assembled/fast transient modes. No silent fallback.
- The coupled path uses the *actual* frozen resident A/G/D/C matrix-vector products and existing B-transpose nodal correction, existing PMIS/PCG, and a persistent right-preconditioned FGMRES workspace. Momentum/continuity row scales are frozen per linear solve; true scaled residual is recomputed after each restart. AMG preparation happens once outside Krylov iteration. V and Z basis vectors remain on the GPU; dot-product scalars, small Hessenberg matrix and rotations are on the host. This first wrapper is not yet CUDA-graph optimized; the restart increases memory use. At restart 24 the FP64 Krylov storage is approximately 54 full reduced NSE vectors. It does not couple turbulence into the Krylov system.
- Both options retain actual nonlinear convergence checking and output compatible checkpoints/VTU/history files. Fixed-count tests are not reported as converged. `RESIDENT_FGMRES` lines and history report true residual and FG/pressure counts. Physical diagnostic reassembly and field downloads are scheduled (at least once at the final step); they are not part of the resident production timing. Surface integration uses the existing BF3 postprocessor.

## Install

Close LiteSolve-A. Extract the M4 ZIP in Downloads. Run using the GUI Python, choosing the actual solver Python independently:

```
cd "$HOME/Downloads"
export NVCC=/usr/local/cuda-12.2/bin/nvcc
export CUDA_ARCH=sm_86
"$HOME/litesolve-gui-venv/bin/python" LiteSolve-A_Unified_M4/install.py \
  --target "$HOME/Downloads/LiteSolve-A_Unified" \
  --solver-root "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite" \
  --solver-python "$HOME/miniconda3/bin/python" --gpu 1 --threads 16
```

Installer gates: old+new GUI contract tests, two C++ host tests, pinned native CUDA build/audits, real CUDA PMIS saddle-point self-test, two eight-step fixed-count BF3 pipe smoke tests including original native parity audits, six coupled true residuals and actual outputs. Only after all gates pass are the GUI and unified dispatcher changed, with backups. A failing build leaves the existing GUI/solver untouched and keeps the isolated candidate directory for diagnosis. Do not delete an existing worktree just to retry: pass `--engine "$HOME/NodalS_LITE_PERF10_RESIDENT_retry"` to create a fresh worktree. The Git fetch may require network/authentication if the pinned commit is not already present.

Launch with the existing Qt environment:

```
cd "$HOME/Downloads/LiteSolve-A_Unified"
QT_QPA_PLATFORM=xcb "$HOME/litesolve-gui-venv/bin/python" -m nodals_gui
```

Choose RANS, steady, GPU, and a new resident mode. BF3 is selected automatically. Set the actual inlet speed, viscosity and turbulence; zero outlet traction. Use the same mesh for both modes. Prepare the case again after changing solver mode.

## Controlled workstation timing

```
cd "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
python3 -u retest_resident.py --gpu 1 --threads 16 --outer 50
```

Use `--case /absolute/path/to/project/model.case` to repeat on the exact GUI mesh, if compatible. This runs assembled SIMPLE, PERF10 SIMPLE, assembled FGMRES, PERF10 FGMRES. The script sets BF3 and identical physical input for all four, saves independent logs and prints the late median production ms/outer, MIUPS, full execution time and physical diagnostics. Since inner algorithms differ, fixed-step throughput is not time-to-solution. Follow with `--converge --outer 1200` to check true nonlinear convergence and physical fields. Do not treat fixed-count runs as numerical validation.

## Local verification limits

No CUDA toolkit/device or live Qt here. The native CUDA tests, actual CFD smoke tests and live GUI must execute on the workstation. The host adapter test uses a mock of the PERF10 vector/CSR operations and a simple pressure inverse, not the actual CUDA PMIS hierarchy. No new speedup is claimed without the controlled test.
