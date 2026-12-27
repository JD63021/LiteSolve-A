# M4.1: resume after the frozen k-production RHS audit failure

M4 successfully built the CUDA libraries and passed its native saddle-point test on the RTX 3060 workstation. Its first pipe smoke test failed the old PERF3 scalar_v0_rhs comparison. The initial pipe field is uniform; its k-production load is theoretically zero. A relative-only comparison is ill-conditioned in that case. The original log does not provide an absolute discrepancy, so the cause is not yet conclusively confirmed.

M4.1 changes only the Python frozen-assembly audit. For the original k-production RHS comparison, the denominator is max(norm(reference), 1e-6 * physical_load_scale), where the scale is the norm of the lumped SST production cap 0.9*k/tau. The existing relative threshold is unchanged. Thus a zero reference with FP32 tolerance 2e-4 allows an absolute discrepancy of only 2e-10 times that load scale. All other comparisons retain their original tolerances. A separate synthetic shear on the same mesh must generate a resolvable production RHS and pass the original relative tolerance; it is not used in the simulation. All checks remain mandatory. Absolute norms are logged.

Resume the exact M4 worktree with:

```bash
cd "$HOME/Downloads"
unzip -o LiteSolve-A_Unified_M4_1.zip
export NVCC=/usr/local/cuda-12.2/bin/nvcc
export CUDA_ARCH=sm_86
"$HOME/litesolve-gui-venv/bin/python" LiteSolve-A_Unified_M4_1/install.py \
  --target "$HOME/Downloads/LiteSolve-A_Unified" \
  --solver-root "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite" \
  --solver-python "$HOME/miniconda3/bin/python" \
  --gpu 1 --threads 16 --resume
```

The installer verifies the pinned commit and all M4-edited source files before reusing the worktree. It reuses matching compiled libraries, retains old smoke logs, and reruns the native test and both 8-step pipe tests. It will only publish the GUI changes after successful smoke tests. No production CUDA code was changed.

Local M4.1 tests: seven new audit tests and seven existing resident case-contract tests passed; both host/mock C++ FGMRES tests passed. Actual modified GPU frozen-assembly audit and CFD smoke tests remain to be executed on the workstation. See README.md for the original M4 options and performance comparison procedure.
