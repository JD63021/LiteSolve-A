# Enayet 90° bend, VMFL030

Launch on Ubuntu with `bash run_enayet.sh`. You can also open Benchmarking → RANS benchmarks → Enayet. This build bundles both PERF10 and PERF13 in app/enayet_engine. The pressure-gradient experiment is disabled. The other LiteSolve workflows keep the original engine.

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

- Use **First radial height** in metres or enter a centroid y⁺ and press **Set height**. The estimate uses smooth-pipe Colebrook at Re 43,000. The solver measures the actual y⁺ from wall shear.
- The default full-domain grid reproduces the 8,748-tet mesh. One radial wall layer and four interior layers use 12 circumferential divisions, then 6, 12 and 9 longitudinal intervals. The code verifies reflection of the entire connectivity across the bend midplane. With height fixed, change interior layers to refine radially. The other widths are determined by a geometric series. The estimate permits the wall tet centroid to lie at one quarter of the local projected height.
- **Gmsh 5** uses a full 3D Delaunay fill with a radial size field and the BoundaryLayer plugin. Gmsh inserts the specified wall layers, then the mesher splits hybrid parents into conforming tetrahedra. This mesh does not impose mirror symmetry. Try first height 0.05 m, one layer, surface h 0.16 m and core h 0.18 m. Keep the wall inputs and reduce core h to 0.10 m. This regenerates the mesh, so surface triangles can change slightly. Mesh size is a target. Compare actual centroid distances in mesh.json. The cell limit is checked after Gmsh generation, so refine in stages.
- Generate a mesh, inspect the inlet and midplane sections, then select Solver. Reuse a mesh folder to load its settings, rerun it unchanged or modify the settings and generate a new mesh. Repeated solves have distinct output directories.

## Solver and output

Use the same solver and mesher Python installations as LiteSolve. Check Paths if detection fails. Gmsh meshing needs Gmsh 5 with plugin.setNumbers, NumPy, SciPy and Matplotlib. GPU execution uses the bundled source and requires nvcc, g++, NumPy, SciPy and Numba. The launcher selects the physical GPU by the index in Solver. Run without setting CUDA_VISIBLE_DEVICES. Select **Validate without GPU** to check the case and mesh.

The diameter is 1 m, Rc/D is 2.8, with 5D upstream and 15D downstream. The 1/7 inlet is normalized by discrete flux. Bulk speed is 1.000008 m/s. Kinematic viscosity is 2.3256e−5 m²/s. Minimum τ defaults to 1e−12 s. Choose original k–τ SST or the experimental two-layer k production and destruction treatment. The latter replaces the k source and sink only for single-wall-face owner tetrahedra. It keeps the original τ equation and centroid Spalding wall law. This is a separate model from Fluent's RNG k–ε.

Follow checkpoints to compare speed magnitude at the 75° midplane diameter with the 12 interior Enayet markers and the digitized Fluent VMFL030 curve. Each latest run contains Enayet75.png, markers75.csv, profile75.csv, summary75.csv and the original solver files. Use Saved run to reopen a directory containing case.json and checkpoint.npz. The sampler evaluates the actual tetrahedra and the BF3 face bubble correction. Samples outside a faceted wall are left blank. Recovery means speed at 0.8501D minus speed at 0.6988D measured from the outer wall. INTERIM and UNCONVERGED results are diagnostic only.

The experimental markers and Fluent data are approximate digitizations retained from the earlier TetEnayet and EnayetPG comparisons. VMFL030 is documented at https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/fbu_vm/Hlp_VMFL030.html.
