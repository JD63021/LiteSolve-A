NodalS-lite Stage 1: pressure auxiliary PCG verification patch

Only unified/coupled.py and unified/native_linear.cpp are replaced; the
native CFD/RANS assembly and original SIMPLE code are unchanged. The installer
checks the exact Stage 1 source, compiles both libraries and runs independent
CPU and CUDA regressions BEFORE replacing the installed files. Run while no
solver job is using these libraries. Keep the printed backup directory.

Options in editable .case (FGMRES + PCD):
  pcd_aux_solver: "pcg" (or "vcycle", the old default)
  pcd_aux_rtol: 1e-7
  pcd_aux_maxiter: 500
PCG uses a symmetric AMG V-cycle with safe Jacobi scaling per level and checks
the independent true residual of each auxiliary solve. An inner cap miss is
reported by matrix name and stops execution. PCD_AUX_PCG reports per-outer-
iteration maxima, totals and worst achieved true relative residuals.
The coupled_amg_cycles setting continues to apply to the original V-cycle
mode and SIMPLE cleanup. No changes to the PCD operators, inlet Robin or
auxiliary outlet conditions. No added PSPG correction in this patch.

The current hierarchy generator remains PyAMG for verification. The V-cycle,
PCG and FGMRES are executed natively. This is NOT the final NodalS PMIS-AMG
integration or a performance-optimized implementation. CUDA compilation and
actual pipe CFD remain workstation tests. Local OpenMP regression passed,
including 1600 unknown multilevel synthetic SPD mass and anisotropic Laplacian
problems. The original Stage 1 algebraic regressions also passed.
