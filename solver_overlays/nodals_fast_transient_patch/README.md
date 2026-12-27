# Unified fast transient laminar (M4.3 resident monolithic AMG)

Install after the multiport patch. No changes to the steady laminar/RANS, BF3/DCC, or assembled transient native libraries. New standalone source under `unified/fast_tgv`, recovered from NodalS_TGV_M4_3 (the successful original 128^3 point-Jacobi study). Existing TGV case files and periodic geometry/metric retained. New named route uses the invariant Bazilevs metric of unified transient, exact prescribed velocity, natural outlet traction, weighted true residuals matching the assembled path, BDF1 startup and BDF2 histories, fixed time step. Geometry calculated in FP64 and stored in FP32 as in the mixed-precision branch. Nonlinear field state and weak-defect accumulation in FP64, operator/preconditioner and Krylov vectors FP32. No pressure Schur, PCG or PyAMG needed by this resident monolithic path; original TGV shared coarse interpolation is used, not the pressure PMIS builder. Named path reuses `prepare_laminar` and output callbacks, including initial FP64 assembly for pressure audit and residual normalization; no Python matrix assembly between steps. No wall model/LES closure or slip in this milestone. Unsteady Dirichlet history starts from rest and applies the plug trace after copying previous state; pressure is NOT artificially pinned on open outlet cases. OpenMP scatter/reduction races are handled explicitly. Periodic TGV regression retains original unweighted norms and legacy metric.

Install (from your extracted package):

```
CUDA_VISIBLE_DEVICES=1 bash nodals_fast_transient_patch/apply.sh "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
```

CPU-only installer: append `cpu`. Installer runs native independent named and periodic tests before replacing entrypoints. Backups retained, no Git changes. CUDA requires original CUDA toolkit, tested here only on CPU. Original 128^3 run not repeated.

```
cd "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
python3 -u retest_fast_transient.py --backend both --threads 16 --gpu 1 --dt 5 --end-time 50
python3 -u retest_fast_transient.py --backend both --threads 16 --gpu 1 --dt .05 --end-time .5 --smoother point
```

Each backend runs assembled reference and chosen monolithic smoothers. All three smoothers tested by default: point (original TGV production choice), 4x4 block, cell ASM. Each accepted step audited by native true residual; comparison PASS requires convergence, final flux <0.1%, field and pressure-history differences <0.1% versus assembled reference. Timing includes native march including callbacks; separate initial compilation/host graph setup is reported in wall time. Use `--case path/to/existing/laminar.case` for named manifolds, `--scheme bdf1`, `--refresh 5` for more frequent coarse Galerkin rebuild, `--no-graph` for CUDA debugging. `--restart` defaults to 24 for named tests. Editable generated cases can be rerun using `run_unified.py`; `transient_backend=fast_mono`, `fast_smoother=point/block/asm`, `schur=simple`, `flow_solver=fgmres` (no PCD or SIMPLE applied inside fast_mono). The solver uses shared node transfers and numerical RAP on the full four-field block matrix. Static hierarchy and GPU buffers persist over the time loop; fine values update each Picard correction, coarse matrices refresh on BDF order change and optional refresh interval. Fixed velocity rows remain identity; corrections at those nodes are zero. VTU/PVD, checkpoints, residuals and per-port flow report same schema as assembled route.

The original TGV runner remains accessible under unified/fast_tgv (`verify.py`, `run.py`, `tgv16.case`, etc.). DCC/WMLES, SGS models and variable viscosity are deliberately excluded. Do not label the current no-explicit-SGS computation a validated LES model. The inherited original TGV source came from the user's NodalS code; keep inherited notices/Apache 2.0 terms and new overlay GPLv3-or-later notices for eventual repository licensing.
