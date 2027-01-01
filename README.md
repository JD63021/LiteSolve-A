# LiteSolve-A for Linux | RANS and laminar benchmarks

An open-source CFD workbench built around NodalS-lite. LiteSolve-A provides an editable stepwise workflow, an expert interface, a benchmarking workspace and a separate adaptive mesh-study workspace.

## GPU P2/P1 with optional invariant VMS

Run `ARCH=sm_86 bash launch_p2p1.sh` to open RANS benchmarks with P2/P1 preselected on GPU 0. The solver uses affine tets, BF3 wall flux correction, k–τ SST and FP32 inexact SIMPLE with the PERF10 sweep counts and pressure tolerance. Start with grad-div on and SUPG and PSPG off. See the [P2/P1 guide](docs/p2p1.md) for outputs, controls and verification.

## GPU BR/P0 with k–τ SST

Launch with `ARCH=sm_86 bash launch.sh`. Select **GPU BR/P0** in Stepwise or Expert under **Physics & solver**, or in **Benchmarking → RANS benchmarks**. Each inlet can have its own speed, k and ω. Each outlet can have its own traction pressure. Run `ARCH=sm_86 bash run_br_ports.sh --gpu 0 --threads 16` for a small pressure-split check. See the [BR/P0 guide](docs/brp0.md) for installation, benchmarks, controls and verification scope.

## Enayet 90° bend

The Enayet launch defaults to invariant PERF10 SIMPLE with Original SST and a 1/7 power-law inlet. Integrated production and destruction remains selectable. The Solver tab accepts a Pipe43000 comparison/sections.npz for an interpolated 400D inlet. Use `bash run_enayet.sh --tets 915151` to select a unique saved Gmsh mesh of that size. Both PERF10 and PERF13 retain Original SST as a selectable baseline.

Run `bash run_enayet.sh` to open the [Enayet bend workspace](docs/enayet.md) with structured, Gmsh 5, square-core O-grid and hybrid meshes. The hybrid option can extend Delaunay refinement through 25% or 50% of the downstream pipe.

Use `bash run_enayet_bf3.sh` for **P1+BF3/P0** with monolithic FGMRES, global Schur correction and k–ω SST. [Reuse an existing BF3 build or build it once](app/bf3p0/README.md). The GUI never compiles this solver. All Enayet solver choices share the mesh controls and live 75° comparison against Enayet measurements and commercial code public data.

## Turbulent pipe (500D)

Open the RANS benchmark with `bash run_pipe_500d.sh --gui`. To mesh and solve on GPU 0 directly, run `bash run_pipe_500d.sh --gpu 0 --threads 16`. See [500D pipe setup, mesh controls and pressure reports](docs/pipe_500d.md).

## Minimum τ

For GPU resident PERF10 or PERF13 RANS, set **Minimum τ [s]** on the Physics page before preparing the case. New GUI cases use `1e-12`. Enter `1e-8` to compare with the original unscaled pipe runs. The value is stored in `model.case` and `case.json` as `tau_floor_s`. The solver logs `TAU_FLOOR` in seconds and internal units.

The bound applies to free τ updates, SST integrands and eddy-viscosity projection. Prescribed inlet and wall values, ω safeguards and distance limits are unchanged. PERF13 converts seconds to the solver time scale. A case without the new key retains the previous internal bound.

Run `bash launch.sh` on your existing Linux installation. The first PERF10 or PERF13 solve builds any required CUDA library. The packaged PERF10 launcher reuses the installed resident solver and creates its own worker in `.tau-cache`. You can change the bound between runs without recompiling.

## CPU MPI quick start

Run **bash launch.sh** from this folder. In **Benchmarking → RANS benchmarks**, choose **CPU MPI SIMPLE** and set **CPU cores (MPI)** before opening a case. **Edit sweeps, PCG and AMG…** changes the defaults for the six RANS cases. To adjust one case, use the same button under **Physics & solver** and prepare the case again. The first solve automatically builds the bundled C++ worker. See the [CPU MPI guide](docs/cpu_mpi.md) for setup, mesh reuse and results. The existing GPU and laminar workflows are unchanged.

## Features

- Stabilized P1/P1 tetrahedral finite elements for incompressible laminar and k–tau SST RANS flow.
- OpenMP CPU and NVIDIA CUDA GPU solvers: SIMPLE, coupled FGMRES with SIMPLE or PCD-based preconditioning, and fast BDF1/BDF2 laminar flow with monolithic AMG.
- GPU-resident PERF13 FP32 SIMPLE and PERF10 SIMPLE or FGMRES with SIMPLE for centroid BF3 RANS. Assembled RANS also supports pointwise-impermeable DCC.
- Gmsh CAD meshing (including Gmsh 5 boundary layers), custom tetrahedral meshes, independent named boundary groups, pressure/traction integration, residual monitoring and ParaView export.

## Benchmarking

Run `bash launch.sh` from this folder and open **Benchmarking**. Choose **RANS benchmarks** or **Laminar benchmarks**. Each case has its own workspace.

### Reuse benchmark meshes

Open **Schäfer–Turek 3D** to load the saved Gmsh mesh from the converged 224-iteration run. If the GUI cannot find that run, choose the results parent and click **Find refined mesh**. The earlier Gmsh settings are clearly marked when used as a fallback.

The six original RANS benchmarks and the 500D pipe offer **Saved mesh → Last run → Load mesh**. This opens a new project with the latest available mesh for that benchmark. The two step widths have independent histories. Review the physics and boundary conditions separately. When only settings are available, generate the mesh in **Mesh controls**. The archived Ahmed option uses the included A8 mesh.

Run `bash mesh_presets.sh` to list the chosen runs and write a small settings file in Downloads. Add `--root "/path/to/results"` for a custom search location. To package the application with the selected presets for another workstation, run `bash mesh_presets.sh --share`. The resulting `LiteSolve-A_Benchmarks_*.zip` includes available mesh volumes and settings. Add `--light` to keep only the cylinder volume and the RANS settings. This local export leaves the original runs in place and excludes their flow fields and logs. Check the printed list for missing cases before sharing.

### Laminar benchmarks

- **Hagen–Poiseuille pipe.** Choose a 50D mirrored O-grid or Gmsh tetrahedra. Compare five pressure losses and the axial velocity profile at 25D with the fully developed solution. Uses the existing assembled NodalS CPU or GPU solver.
- **[Hagen–Poiseuille MMS convergence](docs/pipe_mms.md).** Run a short pipe on successively finer P1/P1 meshes. Review full-volume velocity and shifted pressure L² errors, measured orders and residuals. Use **View CPU example** to inspect the supplied four-level run.
- **Schäfer–Turek 3D cylinder at Re 20.** Use the original NodalS P1/P1 laminar GPU solver with segregated SIMPLE. Use a mirrored O-grid, Gmsh 3D Delaunay or a saved mesh. Follow pressure and skin-friction forces, drag, lift and midspan pressure difference. The [3D-1Z guide](docs/laminar.md#schäfer-turek-3d-cylinder) explains how to repeat a run.

The [laminar guide](docs/laminar.md) covers mesh controls, equations, outputs and reference values.

### RANS benchmarks

The six original RANS cases offer CPU MPI SIMPLE and GPU-resident SIMPLE with BF3 and centroid k–τ SST. The original GPU defaults remain in place until you choose the CPU option.

- **[Turbulent pipe (500D)](docs/pipe_500d.md)** compares pressure drop over the full length and ten 50D windows against commercial code public data for the full pipe and the smooth-pipe friction correlation for each section.
- **[Enayet 90° bend](docs/enayet.md)** compares the speed profile at 75° against digitized measurements and commercial code public data. It includes structured and Gmsh meshes, a 1/7 inlet and optional developed profiles.
- **Turbulent pipe, 50D.** Choose the diameter and Reynolds number and compare five pressure-drop windows with smooth-pipe Colebrook predictions.
- **Sudo 90° circular bend.** Reproduce the earlier 104 mm, Re 60,000 setup with a normalized one-seventh inlet. Compare secondary-flow decay and axial velocity profiles against approximate Sudo and Kim et al. reference data.
- **Choi 180° square U-bend.** Map the developed square-duct inlet to the new grid. Compare five velocity profiles with Choi measurements and Azore CFD.
- **[Ahmed body at 25°](docs/ahmed.md).** Use the editable full-width Gmsh Delaunay mesh without layers by default or load the original 613,056-tet volume. Compare drag and lift against Meile et al. while solving.
- **[Vogel–Eaton backward-facing step](docs/step.md).** Choose adjustable mirrored tetrahedra or Gmsh Delaunay with wall layers. Estimate first heights and compare midspan and span-averaged reattachment with 6⅔ step heights.
- **[Backward-facing step • 3H slip sides](docs/step.md#3h-slip-benchmark).** Run the quasi-2D step on the earlier 1,183,104-tet mirrored grid or use Gmsh with optional wall layers. Track reattachment errors against the Vogel–Eaton reference.

Use **Live Moody**, **Live Sudo / Kim**, **Live Choi / Azore**, **Live drag & lift** or **Live reattachment** on **Solve & results** to follow the latest complete checkpoint during a solve. Use the corresponding saved or running case button on **Geometry** to join an existing run. The default checkpoint interval is 100 iterations for the step and 50 for the other cases.

On **Geometry**, the straight pipe and Sudo bend offer Gmsh or **Globally symmetric • graded O-grid**. Choi uses the mirrored square grid. On **Mesh controls** choose the first normal thickness, preview the inlet and check the predicted cell count. The default growth ratio is 1.2. Confirm the achieved y⁺ after solving.

For an existing M5.2 installation, run `bash launch.sh` from this folder. It opens this version alongside the installed GUI. Both step cases default to PERF13. Other RANS benchmarks retain PERF10 and offer PERF13 in the solver list. The first PERF13 launch builds its own CUDA libraries with nvcc and g++. The existing PERF10 installation stays intact. See the [benchmark guide](docs/benchmark.md) for the optional assembled inlet update and the comparison procedure.

## Reuse a prepared SIMPLE mesh

Run these commands from the extracted release directory, setting PROJECT to your project folder.

```bash
PROJECT="$HOME/Downloads/LiteSolve-A_Unified_results/project_YYYYMMDD_HHMMSS_ID"
bash run_perf13.sh "$PROJECT" --check
bash run_perf13.sh "$PROJECT" --gpu 1 --threads 16
```

This starts from the saved mesh initial conditions and writes a new run. A previous resident run folder containing case.json also works. See the [step guide](docs/step.md) for numerical settings, live results and memory reporting.

## Full installation including GPU solvers

Linux, Python, a C++17/OpenMP compiler, Git, and an NVIDIA GPU with the CUDA toolkit for the complete beta build. Gmsh 5 with the boundary-layer plugin is required for 3D layer insertion; Gmsh 4 can generate ordinary tetrahedral meshes. Install ParaView separately for external visualization.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export NVCC=/usr/local/cuda/bin/nvcc  # adjust to your toolkit
export CUDA_ARCH=sm_86              # adjust to your GPU
.venv/bin/python tools/install_beta.py --gpu 0 --threads 8
```

Use the launch command and solver paths printed by the installer. Existing installations are not overwritten. Users of an existing M5.2 installation can skip this installation step. A separate Gmsh 5 Python environment can be selected in the Geometry page. See [installation details](docs/install.md).

## License

GPL-3.0 beta distribution; inherited Apache-2.0 NodalS and MIT component notices are retained. External tools and libraries retain their respective licenses. See [license and source provenance](licenses/PROVENANCE.md).

## Check the Linux benchmark integration

Run these checks from the repository root in an environment with the GUI dependencies and a C++17 compiler.

```bash
export QT_QPA_PLATFORM=offscreen
export PYTHONPATH="$PWD/app:$PWD/installers:$PWD/installers/resident/resident:$PWD/installers/resident"
python3 -m unittest discover -s tests/gui
python3 tests/enayet_inlet.py
bash tests/check_enayet_pd.sh
```

The checks cover case preparation, postprocessing and host execution of the Enayet element code. A full CUDA flow run requires a separate GPU test.
