# NodalS-lite PMIS AMG integration (following Stage1 + auxiliary PCG patch)

This is a local overlay, not a new repository. No changes to the physical NSE,
PSPG, turbulence, or auxiliary PCD Robin/outlet boundary conditions. The existing
segregated SIMPLE predictor, pressure PCG and corrector are retained.

## AMG paths

- `--amg nodals` (default): original deterministic NodalS PMIS / ext+i / PtAP
  host functions, imported unmodified from pinned fast-transient commit
  95f7493e09a4b7bae8aa75c5fff62a7e066eb7ee. Negative strength by default;
  absolute strength proxy on the positive mass matrix; actual matrix values
  used unchanged in all Galerkin products, smoothing and Krylov operators.
- `--amg pyamg`: original SA interpolation reference, using the same native
  smoothers. `--amg legacy` keeps the older segregated-only path.
- `--amg-smoother l1jacobi` (default) or `mcgs` (forward pre, backward post),
  `jacobi` also available. `--amg-sweeps 2` sets sweeps on each side of the
  coarse correction; `--amg-omega` selects relaxation in (0,1]. Default 0.85
  for L1 Jacobi, 1 for MCGS, .72 for weighted Jacobi. Paired sweeps and SPD
  terminal inverses preserve the symmetry required by pressure PCG.
- Covers segregated SIMPLE pressure Schur and coupled SIMPLE Schur (including
  PCD cleanup), PCD mass and PCD interior pressure Laplacian. The Fp matrix
  is a product, not an AMG solve. Turbulence scalar BiCGStab unchanged.
- Coupled numerical refresh reuses the transfer matrices; native CPU PtAP.
  PCD auxiliary hierarchy is built once per run; native buffers still uploaded
  for each linear solve. No claim of complete GPU residency or GPU PtAP yet.
  The inherited segregated V-cycle keeps FP32 arithmetic; coupled uses FP64.

## Install

```bash
cd "$HOME/Downloads"
tar -xzf NodalS-lite_nodals_amg_patch.tar.gz
export NVCC=/usr/local/cuda-12.2/bin/nvcc CUDA_ARCH=sm_86
CUDA_VISIBLE_DEVICES=1 bash nodals_amg_patch/apply.sh \
    "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
```

Installer verifies previous sources, imports the pinned upstream host headers
from Git, compiles all four native libraries plus host PMIS, runs independent
regression fixtures on CPU/GPU before replacing files, and saves a backup.
No CUDA runtime exists here; local tests used geometric interpolation to test
the new smoothing implementation, independent of upstream PMIS. Actual PMIS
and inherited native SIMPLE compilation and tests run on the workstation.
If only CPU build is desired append `cpu` to installer; GPU is explicitly
blocked until rebuilt. If a test fails, no old libraries are replaced.

## Repeat validation

```bash
cd "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
python3 -u retest_amg.py --backend both --threads 16 --gpu 1 --short
```

Runs segregated SIMPLE, coupled SIMPLE-full, PCD-full with PCG on the original
laminar pipe, using both smoothers and backends. Omit `--short` for lower/full
and PCD+cleanup too. Use `--suite multiport` and then `--suite rans` only after
pipe results. Summary CSV and logs are printed at the end. A failure is recorded
and does not skip other tests. `--amg pyamg` is an optional independent comparison.
For manual PCD use the original laminar_pcd_pcg.case, not the fixed V-cycle case.
No existing cases are overwritten. The transient solver, new PSPG-corrected PCD
form and CHT remain separate future integrations.
