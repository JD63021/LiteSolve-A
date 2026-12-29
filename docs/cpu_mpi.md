# Multicore CPU benchmarks

Use the Linux LiteSolve-A GUI environment that already opens the benchmark suite. The CPU route includes its own solver source and mesh adapter. The GPU and laminar routes retain their existing installation requirements.

## Launch

From an extracted release, run `bash launch.sh`. Open **Benchmarking → RANS benchmarks**. Choose **CPU MPI SIMPLE • index16** and select the number of physical cores. The maximum follows the cores available to this process and the initial value is capped at 16. This selection applies when opening a case. **Keep individual case settings** leaves each workspace as you last set it.

1. Open the pipe, a bend, Ahmed body or either backward-facing step.
2. Use **Saved mesh → Last run → Load mesh** to compare on your previous mesh. You can also use a fresh mesh. Check the project parent folder if saved runs are missing. The Ahmed A8 mesh is included.
3. Check the solver, core count, relaxation and stopping criteria in **Physics & solver**. The Gmsh thread count on the mesh page only controls meshing.
4. Review the boundary conditions. Generate the mesh if required. Click **Prepare editable case** and check the editable case. After changing solver settings or the core count, prepare again. You can reuse the existing mesh.
5. In **Solve & results**, click **Start solve** once. The launcher starts one MPI job for that benchmark. **Stop solve** stops that job and leaves the completed outputs in its result folder.

## Adjust the numerical settings

Click **Edit sweeps, PCG and AMG…** on the RANS menu to choose common settings. Use the same button under **Physics & solver** to adjust an individual case. **OK** applies the changes, **Cancel** discards them and **Restore Defaults** restores the original index16 settings in the dialog. Prepare the editable case after changing the controls. This preserves the mesh and writes the settings to `model.case`.

### Sweeps and PCG

Set the number of local forward Gauss–Seidel sweeps independently for momentum, k and τ. The default is two for each. The interior momentum refresh interval is measured in outer iterations. Use 1 to refresh every iteration.

The pressure correction starts at zero. Let **b** be the right-hand side of the pressure correction equation and **r** the true residual computed with the current double-precision Schur matrix. PCG accepts a correction when

**‖r‖₂ ≤ max(ATOL, RTOL × ‖b‖₂)**.

RTOL is dimensionless. ATOL uses the units of the assembled residual norm and depends on the mesh and equation scaling. The defaults are RTOL 0.1, ATOL 0 and a cap of 60 iterations. Zero disables either tolerance, and at least one must be positive. Scientific notation such as `1e-4` works. A large ATOL can accept a zero correction. The log reports the absolute residual and target so you can check for this. An iteration that reaches the cap above the target counts as a pressure miss. The outer SIMPLE convergence criteria remain separate.

### AMG and Level sweeps

One AMG V-cycle preconditions each PCG iteration. The pressure solve has one pair of tolerances. The V-cycle runs its fixed sweeps without a separate convergence test.

- **Default sweeps per pass** starts at 1. Each nonterminal level uses that many L1 Jacobi sweeps both before and after coarse correction. The matched counts preserve the symmetry required by PCG.
- **Level sweeps** starts at L0, the finest level. If L0 is 2, L1 is Default and L2 is 3, the editable case contains `"amg_level_sweeps": [2, null, 3]`. With a default of 1 this requests 2/2, 1/1 and 3/3 pre/post sweeps. **Add level** extends the list. The coarsest level always uses a direct solve. Overrides there and beyond the hierarchy are ignored.
- The **AMG** tab also controls L1 Jacobi damping, the interpolation cap (1 to 4 entries per row), fine-matrix refresh, coarse-matrix refresh interval, mixed or double precision and optional per-level timing. PCG and its true residual check stay in double precision.
- The run log lists the active levels and counts. In `result.json`, `amg_effective_sweeps` lists counts per pass, ending with 0 for the direct level. `pressure_misses` counts failed combined tests. See `history.jsonl` for the true residual, right-hand side norm and target at each step.

## Build and environment

The first CPU solve builds the native worker in `app/cpu_mpi/build/cpu_mpi`. The first build can take longer than the mesh preparation. The GUI uses the solver Python selected on **Geometry**. Use an environment with compatible NumPy and SciPy packages. CUDA and the external unified solver folder are optional for the six CPU cases. Gmsh meshes require a working Gmsh installation.

On Ubuntu the compiler and MPI packages are `build-essential`, `openmpi-bin` and `libopenmpi-dev`. You can prebuild from the extracted application directory.

```bash
NATIVE=1 bash app/cpu_mpi/mpi/build.sh
bash launch.sh
```

The application detects Open MPI and uses one rank per core with core binding by default. Environment variables `MPIEXEC`, `MPIEXEC_FLAGS`, `CXX` and `MPICXX` override the launcher, binding flags and compilers. If you move a compiled folder to a different CPU, rebuild it on that machine. The application ships source files only.

## CPU solver defaults

- Steady tetrahedral P1/P1 SIMPLE with centroid BF3 wall treatment and the k–τ SST model. The benchmark sets the inlet velocity, turbulence quantities, fluid properties, relaxation and convergence criteria.
- Two local forward Gauss–Seidel sweeps for each of momentum, k and τ. Ranks exchange updated values after each sweep. The interior momentum refresh interval is two outer iterations.
- Weighted spatial partitions, compact symmetric Schur multiplication, double-precision PCG, mixed-precision distributed AMG, four interpolation entries per row at most, and 16-bit local column indices when the local range permits. The pressure tolerance is 0.1 with a cap of 60 PCG iterations. AMG refreshes the fine matrix between full updates every 50 outer iterations.
- The 3H step keeps its pressure relaxation of 0.3 and momentum damping of 0.6. BF3 covers physical and slip faces. Only physical walls contribute to wall distance, wall stress and wall τ. The wide step also supports fixing all components of the sidewall velocity to zero without fixing the sidewall k values.
- The 50D pipe starts from uniform axial flow. Sudo uses the flux-normalized one-seventh profile and Choi uses the three-component developed profile. Both steps use the selected inlet. Ahmed uses the archived or remapped initial velocity.

## Compare runs

The log reports the rank count, mesh size, pressure iterations, true pressure residual and step times. The run folder contains case.json, a summary in result.json, diagnostic rows in history.json, full per-step timers in history.jsonl, the latest checkpoint.npz, and VTU files. The live benchmark viewers read completed checkpoints. Stop and iteration-limit results do not count as converged.

MIUPS is millions of tetrahedra updated per second, using mean production time per outer iteration including AMG updates. It excludes mesh preparation, diagnostic assemblies and file writes. Worker memory is the sum over MPI processes at the last step, using PSS where available and RSS otherwise. The separate preparation process is reported in the log.

The 12-step channel comparison motivated the index16 settings. A different rank count changes the local Gauss–Seidel order. The GPU and CPU solvers also use different linear algebra and precision. Compare converged results on the same mesh with identical boundary conditions, tolerances and relaxation. Check flux imbalance and the benchmark observable, such as pressure loss, reattachment or drag. A short timing run cannot establish physical accuracy.
