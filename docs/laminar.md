# Laminar benchmarks

From the extracted folder run `bash launch.sh`, then choose **Benchmarking → Laminar benchmarks**. The six existing turbulent cases are under **RANS benchmarks**.

## Circular pipe

1. Choose the mirrored O-grid or Gmsh. Enter diameter and initial Reynolds number, then scan. The length stays at 50 diameters.
2. Select the assembled CPU or GPU solver. The default is coupled FGMRES with a full SIMPLE preconditioner. Set density and kinematic viscosity. If you change viscosity, use **Reapply initial Reynolds number** on the boundary page to keep the same Reynolds number. You can also enter a different mean inlet speed there.
3. Keep the stationary no-slip wall and zero outlet traction. For a mirrored mesh, edit the first normal thickness, wall growth, circumferential divisions and axial intervals per diameter. The default first thickness is 0.04 times the diameter. Gmsh accepts bulk and surface sizes, local refinement and optional wall layers.
4. Generate the mesh, review the case and launch from **Solve & results**. Open **Live Hagen–Poiseuille comparison** or follow a saved run from the geometry page. The viewer reads the first iteration, each checkpoint and the final field. It writes tables under `benchmark_live/it_…` in the run directory. The default checkpoint interval is five iterations.

The flow variables are pipe diameter D in m, radius R = D/2 in m, distance from the axis r in m, mean axial speed U in m/s, kinematic viscosity ν in m²/s and density ρ in kg/m³. Reynolds number Re = UD/ν is dimensionless. The inlet has the parabolic shape 2U[1 − (r/R)²]. The discrete trace is rescaled to preserve the specified mean speed across the meshed inlet, with zero velocity on its rim.

For an axial spacing Δz in m, the analytical pressure drop in Pa is 32ρνUΔz/D². The dimensionless Darcy friction factor is 64/Re. The report uses measured inlet flux divided by meshed area for U and the specified diameter for D. Five axial sections span 1–8, 10–18, 20–28, 30–38 and 40–48 diameters. The pressure at each plane is the area average of the piecewise linear field. The last two diameters are excluded. Error is 100 × (computed / reference − 1). The second tab compares velocity at 25D. Its RMS error gives equal weight to each distinct mesh edge intersection and is divided by U.

Launch through this version of LiteSolve-A. Its process-local adapter verifies the parabolic inlet in the installed Stage 1 runner and adds periodic field output. The plain Stage 1 launcher can replace this trace with its usual uniform inlet. The adapter leaves the installation intact and checks the expected runner format before solving.

## Short-pipe refinement study

Choose **Hagen–Poiseuille • MMS convergence** for the [separate mesh convergence test](pipe_mms.md). The default pipe is two diameters long. The four-level CPU example includes all four VTU files.

## Schäfer–Turek 3D cylinder

Open **Schäfer–Turek • 3D cylinder at Re 20**. The default search matches a converged 224-iteration Gmsh run with Cd 6.01929929, Cl 0.0100494362 and Δp 0.169749437 Pa. When **Refined Gmsh default** appears, go straight to **Laminar solver**. A fresh solve copies the mesh into a new project. Use **Generate 3D mesh** only for a new mesh. A regenerated Gmsh volume can differ even with identical settings.

**Find refined mesh** searches again after you change the output parent. **Use saved mesh…** lets you select a different project or run directory. If the selected run cannot be located and there is no included preset, the GUI shows the earlier 0.020 m Gmsh settings.

This case uses your installed Stage 1 NodalS P1/P1 laminar solver with GPU segregated SIMPLE. Defaults are GPU 1, 16 host threads, 2,000 maximum iterations, relaxation 0.7 and tolerance 1e−6. The installed solver must support the GPU backend. Each solve creates a separate run.

A mirrored O-grid remains available. Increase sectors in multiples of eight, span in even increments and adjust rings and streamwise intervals independently. Gmsh 3D Delaunay uses bulk spacing in metres, rim sectors and span intervals on cylinder seams. Increase the mesh cap for larger cases. Both meshes use straight-sided tetrahedra and include the two midspan pressure taps.

### Rerun an existing mesh

Run the following command from the extracted folder to reuse the mesh of the latest DFG 3D-1Z solve under `~/Downloads/LiteSolve-A_Unified_results`. Add `--output PATH` to search another parent folder. Use `--reuse-mesh PATH` in place of `--redo-latest` to choose a specific project or run.

```bash
bash run_dfg3d.sh --gpu 1 --redo-latest
```

A new sibling run starts with fresh fields and the revised benchmark defaults. Only the mesh is reused. The previous run stays intact. To change resolution, generate a new mesh. These examples use the saved default and an explicit mirrored mesh.

```bash
bash run_dfg3d.sh --gpu 1
bash run_dfg3d.sh --gpu 1 --method swept --sectors 64 --rings 16 --span 24 --up 13 --down 45
```

Add `--mesh-only` to inspect the mesh first. Use `--method gmsh --h 0.045` with a Python environment containing Gmsh. The GUI also accepts a separate Gmsh interpreter. Select **Follow / open run** to load any run_3d1z folder during or after a solve.

### Definition and force reporting

[Schäfer and Turek, 1996, case 3D-1Z, Figure 3 and Table 7](https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/SchaeferTurek1996.pdf) defines a channel of length 2.5 m with square side H = 0.41 m. The circular cylinder has diameter D = 0.1 m and extends along z at x = 0.50 m and y = 0.20 m. All four walls and the cylinder are no-slip. The outlet has zero prescribed traction.

The nominal bulk speed U is 0.20 m/s, peak speed Umax is 0.45 m/s, density ρ is 1 kg/m³ and kinematic viscosity ν is 0.001 m²/s. The axial inlet speed is 16 Umax y z (H − y)(H − z)/H⁴, with zero transverse velocity. The default `--exact-nodal` samples the published profile directly at each inlet node. It leaves the discrete flux unscaled. With piecewise linear interpolation, the measured bulk speed and corresponding Reynolds number can be slightly lower than the nominal values. On a mesh without a centre node the measured peak can also be lower. Diagnostics show all three measured values. Use `--normalize-flux` only to reproduce the earlier rescaling to the nominal bulk speed.

The drag and lift coefficients Cd and Cl use the nominal force scale ρU²DH/2 = 0.00082 N for every mesh. The primary measurement follows section 2.3 of Schäfer and Turek. On each cylinder triangle let n be the unit normal from the cylinder into the fluid and t = (nᵧ, −nₓ, 0) the tangent used by the paper. With pressure p in Pa and velocity vector u in m/s, the pressure force per area is −p n and the tangential shear is ρν [t · (∇u) n] t. Both have units of Pa. We integrate their x and y components over the complete cylinder, including the two end strips. The computation converts kinematic pressure to Pa, averages pressure at the triangle vertices and uses the constant P1 gradient in the adjacent tetrahedron. It uses planar faces, so geometric and gradient errors remain mesh dependent.

| Measurement | Use in the GUI | Saved coefficient columns |
|---|---|---|
| DFG surface | Main plots, signed errors and range checks | `cd`, `cl` |
| Pressure and tangential shear | Separate contributions to DFG surface coefficients | `pressure_cd`, `pressure_cl`, `shear_cd`, `shear_cl` |
| Full stress | Direct integration of the solver's pressure and deviatoric stress | `direct_cd`, `direct_cl` |
| Reactions | Interior momentum reactions plus cylinder traction at the end rings | `reaction_cd`, `reaction_cl` |

Enable **Compare forces** to overlay the three methods. **Diagnostics** also lists them side by side. Earlier histories display **Legacy reactions** because their primary columns were reaction-based. A fresh solve is needed to apply the revised inlet.

The tap difference Δp is pressure at (0.45, 0.20, 0.205) minus pressure at (0.55, 0.20, 0.205), in Pa with coordinates in metres.

| Quantity | 1996 interval | Reference for signed error |
|---|---|---|
| Cd | 6.05–6.25 | 6.18533 |
| Cl | 0.008–0.010 | 0.009401 |
| Δp [Pa] | 0.165–0.175 | 0.171007 |

Signed errors are 100 × (computed/reference − 1) using [Turek et al., Table 1, Braack row](https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/TurekMierkaHysingKuzmin2011.pdf). Check the reference intervals and mesh sensitivity independently of solver convergence. Lift in particular can vary substantially with mesh resolution.

Each iteration updates `history.json` and `forces.csv`. The DFG quantity `dp` is the tap difference. The solver's port pressure difference is retained as `port_dp_kinematic` in m²/s². The run directory also contains the case and log, with final fields in `checkpoint.npz` and `vtu/flow_*.vtu` and a summary in `result.json`.

### Example results

Choose **Follow / open run** and select `examples/dfg3d_cpu` in this release. It contains the measured history, final coefficients, mesh and solution VTU of a 93,312-tetrahedron OpenMP CPU check using NodalS segregated SIMPLE. This check used the same numerical defaults with three CPU threads and an iteration cap of 1,000. The GUI starts new runs on the GPU. The example illustrates the difference between a converged solve and agreement with the reference intervals.
