# GPU BR/P0 on Linux

Run `bash launch.sh` in the extracted directory. This solver ships in the app. The first solve builds the shared libraries with make, g++, OpenMP and nvcc. The default target is `sm_86`. Set `ARCH` in the launching shell to change it. Select a solver Python with NumPy and SciPy. The GUI still needs PySide6 and Matplotlib. Use the existing meshing environment for CAD or MSH input.

## Stepwise and Expert

1. Import a named tetrahedral NPZ or MSH mesh, or scan a fluid solid. The legacy verified pipe template still reads the installed NodalS folder. For a self-contained pipe use the RANS benchmark.
2. Under **Physics & solver → NSE solver** select **GPU BR/P0**. Check the GPU index, kinematic viscosity and density. The selection sets steady k–τ SST, GPU execution and the BR wall correction.
3. In **Boundary patches** give each independently controlled opening a distinct group name. Set positive inward speed in m/s, k in m²/s² and ω in 1/s per inlet. Set traction pressure in Pa per outlet. Keep physical wall groups separate from the openings.
4. Finish the mesh or use the imported mesh. Prepare and review the case. Run and follow momentum, continuity, k and τ. The results list outward volume and mass flow for each port. Inflow is negative.
5. Use the output folder for the latest checkpoint and VTU series. A stopped or failed job leaves any complete prior checkpoints intact.

Use a connected fluid region with at least one physical wall, one velocity inlet and one pressure outlet. Tetrahedra are affine. The named mesh audit rejects uncovered and overlapping triangles. For a grouped inlet the velocity points along the local inward normal. At shared inlet vertices the trace and turbulence values use area weights. A prescribed normal bubble recovers the specified integrated flux on each uniform inlet triangle. Benchmark-specific developed profiles keep their own trace. The solver shifts pressures relative to the first outlet, applies the remaining traction loads on both nodal and face test functions, then restores that pressure reference in the saved solution. Pressure is a traction condition. Local cell pressure can differ from that boundary value.

## Quick two-inlet, two-outlet check

Run the following from the extracted directory with the existing solver Python environment active.

```bash
ARCH=sm_86 bash run_br_ports.sh --gpu 0 --threads 16
```

The command builds and solves two 768-tetrahedron cases in a new result folder. Total inlet flow is 0.50 m³/s. Outlet A stays at 3 Pa. The test checks that reducing outlet B from 3.02 to 2.98 Pa increases its flow. It requires convergence, zero linear tolerance misses and checks on the flux of each inlet, the outlet sum, solid faces and cells. The generated raw NPZ files can also be imported into Stepwise. Their companion preparation JSON records the physical input values. Use `bash run_br_ports.sh --host --threads 4` for an explicit OpenMP replay.

## Benchmarking

Choose **Benchmarking → RANS benchmarks → GPU BR/P0** and open a case. The solver is also selectable in the individual workspaces. The existing benchmark-specific geometry, profile and reference checks still apply. For Enayet select BR/P0 on the Solver tab. This option uses the power-law inlet. The 400D transfer remains a PERF10 feature.

```bash
LITESOLVE_ENAYET_BR=1 ARCH=sm_86 bash run_enayet.sh
bash run_pipe_500d.sh --engine brp0 --check --sectors 16 --axial 2 --yplus 35
```

The second command prepares and checks the mesh without solving. Omit `--check` to run it. To start a previously prepared BR/P0 case directly, run the following from the extracted directory with the actual path to the prepared case.

```bash
cd app
ARCH=sm_86 python3 -u -m brp0.runner /path/to/model.case --gpu 0 --threads 16
```

## Numerics and outputs

There are three continuous velocity components per vertex, one scalar normal bubble per face and one pressure per tetrahedron. On solid and slip triangles the normal bubble cancels the integrated face flux. Corner cells can have several such constraints. Each SST integration point uses the nearest point of a physical wall triangle. Spalding sampling uses the owner centroid. This controls mean normal flow on a face and does not guarantee pointwise impermeability or cellwise force balance.

A GPU FGMRES iteration applies diagonal Vanka followed by one full Schur AMG V-cycle. The Krylov and sparse preconditioner buffers use FP32. The solution, divergence audit and selected reductions use FP64. The two scalar equations use six alternating multicolor Gauss–Seidel sweeps each. The host sets up the mesh, sparsity and aggregation once. The GPU retains the iteration and AMG states. Report intervals fetch residuals and output intervals also fetch fields. GUI timing includes monitoring and in-loop output.

| Control | Default |
| --- | --- |
| FGMRES restart / relative tolerance | 6 / 0.04 |
| FGMRES cap | 18, or 36 for Enayet |
| AMG numeric refresh interval | 40 for pipe benchmarks, 5 in Stepwise and other RANS workspaces, 2 for Enayet |
| Initial fresh AMG matrices | First five updates for multiport or Enayet, first update otherwise |
| Flow / scalar relaxation | 0.85 / 0.60 |
| Pseudo-time coefficient | 1.2 |
| Grad-div / momentum streamline / PSPG | 0.1 / 0.2 / 0 |

A smaller AMG refresh interval can help when the initial guess changes rapidly. Use an FGMRES cap divisible by the restart length. Restart lengths 2 through 8 are supported. After the nonlinear stopping test the solver applies 24 mass-projection cycles and checks the nonlinear residual again. Any linear misses, a failed residual recheck or a failed final flux audit leave the run unconfirmed. Flux errors are normalized by prescribed total inlet flow. The final limit is the tighter of the global tolerance and 1e-8.

The checkpoint contains physical nodal velocity, k, τ and ω, BR face amplitudes, connectivity, wall coefficients and P0 pressure divided by density. The nodal pressure array is a display projection. Pressure sections use cell pressure, taking the downstream trace on coincident mesh faces and the internal trace at the outlet. VTU includes cell pressure in Pa, velocity at the cell centroid with all four face contributions, the nodal field and the four local face amplitudes. Surface stress recovery uses projected eddy viscosity. The weak reaction estimate is diagnostic. Wall shear uses the applied wall coefficient and tangential trace.

## Verification scope

OpenMP replay converged on the two-port-pair check, a second arrangement with perpendicular openings, a 28,800-tet 50D pipe at Re 24,000, and two coarse Enayet meshes. The coarse Enayet profiles missed the measured positive recovery at 75°. The 500D pipe and Ahmed checks covered mesh and boundary preparation. The step, Sudo and Choi checks covered a first update and report generation. CUDA compilation targeted sm_86. Runtime verification on an NVIDIA device remains outstanding.
