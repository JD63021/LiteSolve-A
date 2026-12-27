# NodalS-lite unified solver – stage 1 development overlay

New overlay code is GPL-3.0-or-later. The existing NodalS repository is Apache-2.0; its license, notices and vendor obligations remain intact. Do not replace the inherited license until the separate distribution has been audited. No remote repository or branch was changed.

## What this package does

Installs into a **new, isolated** local checkout of `JD63021/NodalS`, pinned at generalized CPU commit `40ca5a93f2597898e6038654517e6be8386dc75d`. It creates a local development branch but does not commit or push. The patcher checks every expected source anchor and refuses to overwrite an existing workspace.

- Common named patch normal plug velocity (`speed_m_s`, optional `normalize_flux` / `flow_m3_s`) and Cartesian velocity (`velocity`) alternatives. Area-weighted inward nodal normals, independent per patch, conflict checks, strong no-slip laminar rim precedence and optional integrated-flow normalization. No fictitious pressure on physical outlets.
- Existing steady laminar and k-tau RANS assembly, SST scalar transport, BF3 wall functions, and native segregated SIMPLE. CPU OpenMP assembly and native scalar solver inherited. CUDA build of the same generalized assembled branch, including a port of the GPU adaptive-wall state upload to its split-wall evaluator. All physical walls supported for the initial tests; slip/symmetry are deliberately rejected pending parity tests.
- Native C++/OpenMP and CUDA FGMRES using the same assembled physical blocks. Weighted, independently audited true residual. Lower triangular and approximate full block factorization. Momentum block GS, pressure Galerkin AMG V-cycles, SIMPLE positive Schur `C+B Q B^T`, `Q` symmetric nodal-block inverse. Full uses actual G for the velocity correction, not merely B transpose. The two factors use the same physical operator.
- Assembled P1 PCD: consistent M, Laplacian K, convection-diffusion F, exact inlet Robin matrix from the actual prescribed trace. Auxiliary outlet restriction with diagonal boundary lift as in the hex H481 implementation. The physical pressure remains free under natural outlet traction. Optional hex-inspired SIMPLE residual cleanup. RANS PCD uses the P1 nodal wind and projected eddy viscosity; exact BF3 corrected-wind PCD auxiliary quadrature remains a future enhancement. PSPG C remains in the physical operator, and in the optional SIMPLE cleanup.
- Coarse pipe Re=20, rotated pipe, two-inlet/three-outlet manifold with unequal outlet targets, and RANS pipe Re=10000 / RANS manifold cases. Independent pressure-gradient, profile, flux and residual postprocessing.
- No PETSc. No new GPU Python dependency. SciPy/NumPy and inherited pyamg assemble the block/AMG hierarchy on host; Krylov, smoothing and multigrid application execute in native code. This is the assembled validation path, not a claim of PERF10 resident GPU speed. Native coupled vectors use FP64 for validation; matrices and hierarchy upload each Picard solve. The original segregated RANS optimizations are retained where compatible; compact/fused device-only paths are deliberately disabled because they do not expose the complete physical operator. Original fast GPU, DCC and TGV branches are not modified.

## Install and build (Ubuntu, RTX 3060)

```bash
cd "$HOME/Downloads"
tar -xzf NodalS-lite_stage1.tar.gz
bash nodals_lite_stage1/bootstrap.sh "$HOME/NodalS_UNIFIED_STAGE1"
cd "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
export NVCC=/usr/local/cuda-12.2/bin/nvcc CUDA_ARCH=sm_86
CUDA_VISIBLE_DEVICES=0 bash BUILD_UNIFIED.sh both
python3 prepare_cases.py --threads 16
```

Run inside the existing NodalS Python environment (NumPy, SciPy, pyamg, numba, Matplotlib; meshio if importing Gmsh). GCC with OpenMP required; CUDA toolkit for GPU. If only testing CPU first, `bash BUILD_UNIFIED.sh cpu`. The build runs native algebraic tests; a CUDA compilation or test error is not hidden. `bootstrap.sh` needs GitHub network access on your workstation.

## First tests: steady laminar

The generated pipe uses D=1 m, nu=0.01 m²/s, rho=1 kg/m³, Re=20, Ubulk=0.2 m/s and L/D=20. Its fully developed Hagen–Poiseuille reference is center speed 0.4 m/s, pressure gradient 0.064 Pa/m and Darcy factor 3.2. Polygonal/coarse mesh and entry effects mean the comparison is approximate. Flux normalization includes the no-slip rim; the requested plug speed represents integrated bulk velocity when normalized.

```bash
C=cases_unified/laminar_pipe.case
python3 -u run_unified.py "$C" --backend cpu --threads 16 --solver simple
python3 post_unified.py --prefix laminar_pipe_cpu_simple
python3 -u run_unified.py "$C" --backend gpu --gpu 0 --solver simple
python3 post_unified.py --prefix laminar_pipe_gpu_simple
```

Then run coupled SIMPLE and PCD on the same mesh:

```bash
C=cases_unified/laminar_pipe.case
python3 -u run_unified.py "$C" --backend cpu --threads 16 --solver fgmres --schur simple --factor lower
python3 -u run_unified.py "$C" --backend cpu --threads 16 --solver fgmres --schur simple --factor full
python3 -u run_unified.py "$C" --backend cpu --threads 16 --solver fgmres --schur pcd --factor lower
python3 -u run_unified.py "$C" --backend cpu --threads 16 --solver fgmres --schur pcd --factor full
python3 -u run_unified.py "$C" --backend gpu --gpu 1 --solver fgmres --schur simple --factor full
python3 -u run_unified.py "$C" --backend gpu --gpu 1 --solver fgmres --schur pcd --factor full
python3 post_unified.py --prefix laminar_pipe
```

Optional PCD cleanup: add `--pcd-cleanup`. If a Krylov solve misses its true residual target, the default is to stop, not accept a misleading convergence flag. Tighten `--fg-rtol` or edit `fgmres_maxiter`, `fgmres_restart`, `coupled_momentum_sweeps`, `coupled_amg_cycles` in the case for experiments.

## Generalized geometry and RANS

```bash
python3 -u run_unified.py cases_unified/laminar_rotated.case --backend gpu --gpu 0 --solver fgmres --schur simple --factor full
python3 -u run_unified.py cases_unified/laminar_multiport.case --backend cpu --threads 16 --solver fgmres --schur pcd --factor full
python3 -u run_unified.py cases_unified/laminar_multiport.case --backend gpu --gpu 1 --solver fgmres --schur pcd --factor full
python3 -u run_unified.py cases_unified/rans_pipe.case --backend cpu --threads 16 --solver simple --wall-sampling centroid
python3 -u run_unified.py cases_unified/rans_pipe.case --backend gpu --gpu 0 --solver simple --wall-sampling centroid
python3 -u run_unified.py cases_unified/rans_pipe.case --backend gpu --gpu 0 --solver simple --wall-sampling adaptive
python3 -u run_unified.py cases_unified/rans_multiport.case --backend cpu --threads 16 --solver simple
python3 -u run_unified.py cases_unified/rans_multiport.case --backend gpu --gpu 1 --solver fgmres --schur simple --factor full
python3 post_unified.py --prefix rans
```

Use the same tests on CPU/GPU, lower/full and PCD once the first smoke runs converge. Run a common outlet-pressure shift test by editing all outlet `pressure_Pa` values by the same increment in a copied case; compare velocity and pressure differences. The existing native pressure-shift audit is retained. The cube multiport is a geometry/BC smoke test, not an experimental RANS validation. Outlet target is natural normal traction, not strong static pressure; diagnosed reverse flow is not yet stabilized. No live GUI is launched by this stage. Every run writes a timestamped output directory with `launch.case`, `run.log`, diagnostics, checkpoints and VTU where produced by the inherited runner. Return code 3 means outer convergence not reached; do not treat it as a passed validation.

## PCD boundary and sign convention

Physical system `[A G; D -C] [u;p] = [f;g]`. For right preconditioning, form `q=D Ahat^-1 r_u-r_p` and approximate the positive Schur inverse. With `F=alpha*M + nu_eff*K + convection + R`, `R_ij=integral_inlet((-u_D dot n) N_i N_j)dA`, the PCD sequence is `K^-1 F M^-1 q`. The inlet trace is exactly the same nodal velocity used in the physical Dirichlet condition, including rim and flux normalization. `sum(R)` must equal integrated inward inlet flux. Restrict K to non-outlet nodes, remove F interior/outlet cross-couplings, retain local outlet diagonal response `F_out/K_out`. This matches the H481 auxiliary boundary philosophy without removing physical pressure correction DOFs. It is not a claim that the physical pressure is zero at outlet. Lower omits the velocity correction; full includes `-Q G p`. `pcd_cleanup` additionally computes the mixed residual and applies one approximate SIMPLE full inverse, separately from the triangular/full choice.

Sources audited: `experimental/nodals-lite-generalized-cpu` (`RUN_GENERALIZED_CPU_FLOW.py`, `RUN_GENERALIZED_CPU_LAMINAR.py`, `native.py`); `experimental/nodals-lite-generalized` (`wall_sst/src_a4_adaptive/tet_assembly.hpp`); `experimental/hex-q1-bf2-pcd` (`turbulence/hex_q1_bf2_rans/build_h481/source/pcd_dump.hpp`, `h472_pcd.cpp`).

## Validation status / remaining work

Actually executed in development container: compile the NEW native linear library with GCC/OpenMP, independent 27-node/48-tet assembled P1 block solve with SIMPLE-L, SIMPLE-LU, PCD-L, PCD-LU and optional cleanup, compare to direct sparse solve; normal disconnected inlet and PCD Robin and outlet matrix checks; independent 1600-unknown multilevel native solve with four OpenMP threads and a supplied Galerkin graph. See `COMPONENT_TESTS.txt`. Python syntax checks and shell syntax checks passed. No complete inherited CFD build or nonlinear flow run was executed because the development container cannot resolve GitHub, and no CUDA toolkit/device is available here. The overlay installer and new GPU adaptive hook need their first full build on the workstation. The multilevel test uses an explicit small hierarchy; the pyamg-generated production hierarchies need workstation tests. This is a development candidate, not a validated NodalS-lite release.

Generalized transient BDF1/BDF2 and LES are **not yet connected**. The PCD auxiliary assembler already accepts the BDF mass coefficient, but the physical time/SUPG/PSPG/history terms must be consistently added or the fast-transient assembly generalized. Do not emulate transient flow with a steady mass term alone. `experimental/fast-transient` remains the frozen TGV reference; its monolithic AMG and native FGMRES are the next integration. Steady tests first, then transient pipe, TGV, LES; only after all gates pass integrate into LiteSolve-A and create the separate GPLv3 repository. CHT and reactions are deferred; retain the scalar transport interfaces and inherited SST scalars.
