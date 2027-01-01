# Enayet 90° bend

Launch on Ubuntu with `bash run_enayet.sh`. You can also open Benchmarking → RANS benchmarks → Enayet. This build bundles PERF10 and PERF13 in app/enayet_engine and a separate P1+BF3/P0 solver in app/bf3p0. The pressure-gradient experiment is disabled. The other LiteSolve workflows keep the original engine.

## BR/P0 with k–τ SST

Choose **BR/P0** on the Solver tab or launch with `LITESOLVE_ENAYET_BR=1 ARCH=sm_86 bash run_enayet.sh`. The [BR/P0 guide](brp0.md) describes the pressure and wall treatment. The 75° report includes every face contribution. The check button validates the selected mesh and inputs without running CUDA.

## P1+BF3/P0 with monolithic FGMRES

Choose **P1+BF3/P0** on the Solver tab or use `bash run_enayet_bf3.sh`. For an existing EnayetOGrid build run this from the Linux checkout.

```bash
LITESOLVE_BF3_ROOT="$HOME/Downloads/EnayetOGrid/app/bf3p0" bash run_enayet_bf3.sh
```

A fresh install needs [one explicit build](../app/bf3p0/README.md) for the GPU solve and checkpoint reader. **Validate without GPU** can convert the selected mesh and check the inlet, tetrahedra, face degrees of freedom and solver settings before that build. The working directory contains a separate check folder. Running a case never triggers a BF3 build.

This option uses a 1/7 power-law inlet, k–ω SST, a Vanka preconditioner with global Schur pressure correction, and no SUPG on momentum, k or ω. Choose sampling separately for momentum and ω. The defaults evaluate both at the owner tetrahedron centroid. One-point sampling uses a wall-normal ray with either a specified distance in millimetres or the centroid height. The minimum τ and integrated production and destruction controls apply only to the k–τ solvers.

The 75° profile uses the vertex field and all four BF3 face contributions in each sampled tetrahedron. Reported y⁺ comes from the preceding wall fit. Keep the case, topology cache, and matching state and wall snapshots together to reopen a saved run.

## Use the developed pipe inlet

Run `bash gpu.sh --report` in Pipe43000 to export the current pipe checkpoint if needed. Each report replaces comparison/sections.npz with the reported step. Keep a separate copy to pin a particular checkpoint.

In this package, run `bash run_enayet.sh --tets 915151`. The Solver tab defaults to the 1/7 inlet. When a single report exists under ~/Downloads/Pipe43000/results, its path is suggested. Setting LITESOLVE_ENAYET_PIPE explicitly selects the full inlet. To specify a report, set LITESOLVE_ENAYET_PIPE to its absolute sections.npz path or use **Choose section**. Confirm the step and source status. If the file changes after selection, use **Reload**. **Validate without GPU** checks the mesh and integrated inlet flux. **Solve on GPU** starts a new run.

PERF10 offers three options.

- **1/7 power law** uses the original discrete velocity and uniform k and τ.
- **Pipe 400D · axial velocity only** keeps uniform inlet turbulence.
- **Pipe 400D · axial velocity + k + τ** transfers all three radial profiles. The solver computes eddy viscosity from its own fields.

The 400D station is midway between 350D and 450D. The mapper uses the original pipe triangles, 192 angular samples and 101 normalized radii, as in the pipe report. It averages around the pipe axis and interpolates in r/R. The pipe axial component becomes the bend inlet x velocity, with both cross-stream components set to zero. The wall-function rim values are retained. The inlet takes priority over the wall τ condition on shared nodes. Only velocity is scaled to the target mean speed by integrating the P1 trace over the actual bend inlet faces. The interior starts with the original initialization.

The source must be a Pipe43000 report in SI units at Re 43000. INTERIM is permitted for comparisons. Check source convergence separately. Each mapped run saves inlet.csv and the full prescribed values and source fingerprint in case.json. INLET_CHECK in run.log audits the handoff and checkpoints. The profile plot and summary identify the inlet. Switching to PERF13 selects the original power law.

## Reuse a saved mesh

Run `bash run_enayet.sh --tets 915151` to load a unique matching Gmsh mesh in the saved result folder. Check the loaded path and node count. When multiple meshes match, use `bash run_enayet.sh /absolute/path/to/mesh_folder` or select **Reuse mesh**. Choose **Solver → Solve on GPU**. Each launch starts from the original mesh fields and creates a separate solution folder. The saved solution directories remain intact. The mesh folder’s settings.json and model.case describe the most recently prepared run.

- **PERF10 SIMPLE** defaults to **Original SST**. Select **Integrated production + destruction** to change the k budget. It uses the invariant Bazilevs metric, symmetric degree-six wall quadrature, FP64 global fields and mixed precision assembly. The log identifies the metric and τ floor. The first solve builds separate CUDA libraries.
- **PERF13 SIMPLE** retains the legacy metric, Duffy quadrature and FP32 fields. It supports both Original SST and integrated production and destruction. Changing engine preserves the selected model.
- Both use centroid Spalding, one SIMPLE correction per outer step and PMIS AMG. Compare original SST on the same mesh with identical tolerances. Precision and quadrature also change between engines. Only the stabilization metric was checked for vertex permutation invariance.
- Run `g++ -std=c++17 tests/enayet_metric.cpp -o /tmp/metric-check && /tmp/metric-check` from the package root to check the PERF10 metric without a GPU.

## Compare the two PERF10 models

Keep the same saved mesh, inlet, τ minimum and stopping tolerances. The run log should show `PERF10 WALL_PRODUCTION integrated` with the eligible wall count. Original SST displays `WF0`. Compare the 75° recovery and RMSE at the same iteration or after both runs pass the final audit.

PERF10 uses the same two-layer k model as Enayet PERF13 with double precision wall scalar assembly. A single centroid Spalding state supplies friction velocity. The two-layer integral weights the layers by the tetrahedron cross section. Production replaces the k load and destruction supplies the implicit k reaction, including its contribution to scalar stabilization. The bulk model, τ equation and momentum wall law are unchanged. The fields remain coupled. Integrated mode requires one physical wall face per wall-adjacent tetrahedron. The worker rejects unsupported wall layouts.

Run `bash tests/check_enayet_pd.sh` from the application directory for a CPU check of the geometry and scalar assembly. This checks the local matrix and load against numerical integration, the cached path, switching back to the baseline, and unchanged τ and interior terms at frozen fields.

## Mesh

- **O-grid** sweeps a square core with graded rings and splits each hexahedron into six tetrahedra. **View hexes** opens the parent grid for inspection. The solver uses the tetrahedra.
- **Hybrid** keeps the 5D inlet, wall ring and downstream tail structured. Choose bend only, bend plus 3.75D (25% of the outlet), or bend plus 7.5D (50%). The grid fixes the two join locations across all three choices. Keep the square core to refine an annulus, or clear it to fill the interior up to the wall ring.
- Use a Delaunay target of 0.060 m and reduce it to 0.045 m to refine the selected volume. The default target near the fixed faces is 0.100 m with a 0.60 m axial transition and a 0.08 m radial transition. Gmsh uses Netgen optimization when available and Relocate3D otherwise. The mesh audit checks the interface triangles, orientation, volume and exterior patches. Color mesh.vtu by Delaunay to see the two regions. Changing the outlet extent also regenerates the bend interior. Reuse one mesh for comparisons across solvers.

- Use **First radial height** in metres or enter a centroid y⁺ and press **Set height**. The estimate uses smooth-pipe Colebrook at Re 43,000. The solver measures the actual y⁺ from wall shear.
- The default full-domain grid reproduces the 8,748-tet mesh. One radial wall layer and four interior layers use 12 circumferential divisions, then 6, 12 and 9 longitudinal intervals. The code verifies reflection of the entire connectivity across the bend midplane. With height fixed, change interior layers to refine radially. The other widths are determined by a geometric series. The estimate permits the wall tet centroid to lie at one quarter of the local projected height.
- **Gmsh 5** uses a full 3D Delaunay fill with a radial size field and the BoundaryLayer plugin. Gmsh inserts the specified wall layers, then the mesher splits hybrid parents into conforming tetrahedra. This mesh does not impose mirror symmetry. Try first height 0.05 m, one layer, surface h 0.16 m and core h 0.18 m. Keep the wall inputs and reduce core h to 0.10 m. This regenerates the mesh, so surface triangles can change slightly. Mesh size is a target. Compare actual centroid distances in mesh.json. The cell limit is checked after Gmsh generation, so refine in stages.
- Generate a mesh, inspect the inlet and midplane sections, then select Solver. Reuse a mesh folder to load its settings, rerun it unchanged or modify the settings and generate a new mesh. Repeated solves have distinct output directories.

## Solver and output

Use the same solver and mesher Python installations as LiteSolve. Check Paths if detection fails. Use Gmsh 5, NumPy, SciPy and Matplotlib for Delaunay meshing. The wall-layer plugin requires plugin.setNumbers. The hybrid option uses the existing O-grid wall layer. GPU execution uses the bundled source and requires nvcc, g++, NumPy, SciPy and Numba. The launcher selects the physical GPU by the index in Solver. Run without setting CUDA_VISIBLE_DEVICES. Select **Validate without GPU** to check the case and mesh.

The diameter is 1 m, Rc/D is 2.8, with 5D upstream and 15D downstream. The 1/7 inlet is normalized by discrete flux. Bulk speed is 1.000008 m/s. Kinematic viscosity is 2.3256e−5 m²/s. For PERF10 and PERF13, minimum τ defaults to 1e−12 s. Choose original k–τ SST or the experimental two-layer k production and destruction treatment. The latter replaces the k source and sink only for single-wall-face owner tetrahedra. It keeps the original τ equation and centroid Spalding wall law. The commercial code public data use RNG k–ε.

Follow checkpoints to compare speed magnitude at the 75° midplane diameter with the 12 interior Enayet markers and the digitized curve from commercial code public data. Each latest run contains Enayet75.png, markers75.csv, profile75.csv, summary75.csv and the original solver files. For PERF10 or PERF13, use Saved run to reopen a directory containing case.json and checkpoint.npz. The sampler evaluates the actual tetrahedra and the BF3 face bubble correction. Samples outside a faceted wall are left blank. Recovery means speed at 0.8501D minus speed at 0.6988D measured from the outer wall. INTERIM and UNCONVERGED results are diagnostic only.

Both reference series are approximate digitizations. The experimental markers come from Enayet et al. The comparison curve comes from commercial code public data. Neither series is a LiteSolve-A result.
