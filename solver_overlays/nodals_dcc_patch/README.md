# NodalS-lite: isolated steady RANS DCC centroid verification

For the existing unified checkout with the native PMIS AMG and transient laminar patches installed. The previous BF3 and laminar implementations remain the defaults and are not replaced. No new Git commit is made. DCC is selectable only for steady k–tau RANS with centroid wall functions and physical wall patches. Adaptive sampling is deliberately disabled for DCC. Independent multiport verification is the next milestone, not a claim of this patch.

## Install

```bash
cd "$HOME/Downloads"
tar -xzf NodalS-lite_dcc_centroid_patch.tar.gz
export NVCC=/usr/local/cuda-12.2/bin/nvcc CUDA_ARCH=sm_86
CUDA_VISIBLE_DEVICES=1 bash nodals_dcc_patch/apply.sh "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
```

`cpu` as a second argument installs only the OpenMP assembly. The default `both` builds and tests both assembly libraries and compares frozen CPU/GPU matrices before installing anything. Requires a working current unified checkout, a C++17 compiler/OpenMP and (for GPU) CUDA. Only the launcher is replaced; the old one is backed up. Reapplying the same patch is supported. No previous cases, checkpoints, BF3/laminar libraries or coupled linear-solver libraries are removed.

## Run the same 12 cases as the earlier centroid RANS suite

```bash
cd "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
python3 -u retest_dcc.py --backend both --threads 16 --gpu 1 --smoother l1jacobi
```

Same 50D Re=10000 pipe and proper rigid rotation; segregated SIMPLE, coupled SIMPLE full, coupled PCD+SIMPLE full. Six straight/rotated pairs. `--prepare-only` creates cases without solving. `--backend cpu` or `--backend gpu` limits runs; `--smoother both` also exercises MCGS. `--full-rans` adds lower triangular and pure PCD alternatives (not part of the initial milestone). `--dcc-penalty 4` is the default, inherited from the archived DCC implementation. Retest script writes unique `results_unified/rotation_dcc_*` folders and CSV summaries with physical velocity rotation error, pressure and pressure-gradient errors, k/tau/nut differences, wall-normal leakage, centroid sampling audit, global flux, wall shear, friction-factor comparison, steps and timing. PASS requires solver convergence, the wall/centroid audit, and for pair acceptance 1% rotation and 0.1% flux gates. Physical reference friction error is reported separately and must be assessed, not hidden by the rotation gate.

A single coupled DCC run:

```bash
python3 -u run_unified.py cases_unified/rans_pipe.case --backend gpu --gpu 1 --solver fgmres --schur simple --factor full --wall-normal dcc --wall-sampling centroid --amg nodals --amg-smoother l1jacobi
```

Use `--wall-normal bf3 --wall-sampling centroid` for the existing BF3 path. On the DCC branch `wall_normal=dcc` selects a separate assembly module; the legacy `bf3` flag inherited from the original case is not used for DCC assembly. No new BF3 bubble is introduced. The case uses the existing inlet turbulence, density, viscosity, stabilization and convergence tolerances. New runs start from mesh initialization; do not restart DCC from a BF3 checkpoint.

## Formulation and provenance

The original affine DCC geometry, physical trace VTU export, P1 volume and k–tau SST kernels, interior SIP and upwind terms and null coefficient modes are recovered from the earlier `NodalS_MultiPort_M1.zip` archive (`NodalS_MultiPort/solver.cpp`, `dcc_geometry.py`, and VTU writer). The GPU/CPU DCC archives were consulted. The current validation route ports them to FP64 OpenMP and CUDA, with the existing invariant stabilization metric, four volume points and the unified wall-distance quadrature convention. It does not merely project the final velocity onto wall tangents.

For each wall-owner tetrahedron K and its vertex i, the affine basis map is `L_Ki = I - sum_f d_if n_f^T`, where f runs over its impermeable faces, n_f is the outward unit normal, and `d_if = (x_i - x_opp)/h_f`, where `h_f = (x_f - x_opp) dot n_f` is the positive face height for any point x_f on f (the opposite vertex contributes zero). This construction changes both trial/test functions in the momentum equation and the physical advecting velocity/gradient in the turbulence equations. Normal traces are continuous across neighboring faces, while tangential traces can be discontinuous. Retain the archived symmetric interior penalty consistency, adjoint consistency and upwind terms. A gauge acts only on common null coefficient directions. Use the physical transformed centroid in the Spalding wall law. The DCC-aware PCD convection-diffusion uses the transformed velocity. The original linear solvers, pressure coupling convention, PMIS/AMG, scalar BiCGStab and common Ports class are reused.

The NPZ checkpoint `u` is the global algebraic coefficient vector, not the physical DCC trace. `u_physical_cells` contains the four physical vertex values for every tetrahedron. VTU field `U_DCC` duplicates corrected cell vertices so the viewer does not average tangential jumps away. The rotation audit compares these actual cell traces. Inlet/outlet/section flux can use the original normal trace because DCC preserves the normal on non-wall faces. Direct normal stress plus modeled shear are reported on named walls; this is not BF3 reaction-force recovery. Force outputs need their own validation for quantitative use.

## Verification already performed

Local FP64 OpenMP frozen test on a 162-tet box: max relative rotation discrepancy across all assembled blocks, RHS, wall-state, scalar equations, viscosity and reconstructed velocity approximately 8.0e-15; pressure-shift discrepancy 2.3e-16; pointwise wall-normal velocity exactly zero on fixture; frozen rotated sparse-direct solution agrees to about 1.2e-15. Installer repeats this test (including GPU-vs-CPU comparison if GPU requested).

Local smaller 1536-tet / 425-node pipe test: 36 outer iterations for coupled SIMPLE and hybrid PCD+SIMPLE; each reached the 1e-3 momentum/continuity and 1e-4 change gates. Used DCC OpenMP assembly and existing native PMIS/FGMRES, with independent sparse-direct k/tau solves, not production BiCGStab. See `tests_unified/test_dcc_pipe_reference.py` to reproduce. This is a local nonlinear integration reference, not a full 24576-tet workstation verification, nor an independent validation of friction accuracy.

The CUDA compiler and NVIDIA GPU were unavailable locally. The CUDA path has not been built or executed here; installer gates it on frozen operator parity. Full nonlinear production scalar/BiCGStab, segregated SIMPLE, GPU convergence, and the same-mesh BF3 comparison are pending the workstation runs. DCC assembly is an isolated validation implementation that currently uploads/reassembles matrices, not the archived fully resident optimized GPU solver; do not interpret timings as peak optimized performance. DCC does not guarantee better Moody friction accuracy. The earlier centroid BF3 baseline remains the production option until verification is complete.

License: GPL-3.0-or-later for the unified overlay, with existing NodalS and imported source notices retained.
