# Vogel–Eaton backward-facing step

Use **Benchmarking → RANS benchmarks → Vogel–Eaton backward-facing step**. Start with **Globally symmetric**, **Wall** and the uniform inlet for the earlier Spalding treatment. Choose **Scan step geometry**. The default solver is GPU-resident PERF13 FP32 SIMPLE with BF3 and centroid k–τ SST. PERF10 SIMPLE and PERF10 FGMRES with SIMPLE remain available.

## 3H slip benchmark

Select **Benchmarking → RANS benchmarks → Backward-facing step • 3H slip sides (quasi-2D)**. The span is 114.3 mm, or three step heights. This narrow 3D calculation approximates a two-dimensional flow. Both lateral planes enforce BF3 impermeability with zero tangential traction. The upstream bottom, vertical step, downstream floor and ceiling use wall functions. Only those four surfaces contribute to the SST wall distance and wall y⁺ table.

The reference is the same 254 mm measured in the wide experiment. The 3H width is a modeling choice. The step height, speed, viscosity and upstream and downstream lengths are in the table below. **Earlier 3H** restores the archived mirrored grid with 24 uniform intervals across the span, 211,750 nodes and 1,183,104 tetrahedra. The first heights are 0.30H at the floor, 0.10H at the vertical step and 0.12H at the upstream wall and ceiling. All three heights and the grid counts are editable. **Gmsh Delaunay** starts with one layer per physical wall. Disable layers for a pure tetrahedral mesh.

The uniform inlet is the default. The fitted inlet is also available. Both use the current GUI estimates of uniform inlet k and ω. The PERF13 defaults for the narrow case match the wide comparison with 0.5 flow and turbulence relaxation, 0.3 pressure relaxation, 0.6 momentum damping and both convergence tolerances set to 0.0001. A fresh run stops at convergence or 10,000 iterations. Its project is independent of any wide run.

From this release folder, start one new project and open its monitor with

```bash
bash run_step_3h.sh --gpu 1 --live
```

Append `--mesh gmsh` for the layered Gmsh mesh, `--mesh gmsh --no-layers` for pure Delaunay, or `--mesh coarse` for a smaller structured grid. Append `--check` to prepare and validate the mesh without launching CUDA. The command accepts `--solver-root`, `--mesher-python`, `--profile fitted`, `--outer`, `--threads` and `--output-root`. If needed, reopen the monitor using `bash LiteSolve-A_Live.sh "$RUN"` where RUN is the folder printed after OUTPUT.

Use **Reattachment error** inside the step comparison window. Bars compare the latest midspan and span-averaged crossings for model shear, centroid velocity and wall velocity. The model-shear trend includes checkpoints read by the viewer during this run. Keep the viewer open to collect the trend. An absent crossing is left blank. Positive error means the computed recirculation region extends farther downstream than the reference. Every viewed report also contains `reattachment_errors.png` and `reattachment_history.csv` alongside the floor and wall data. Both step benchmarks use this reporting format.

## Experiment and model

[Vogel and Eaton (1985), Journal of Heat Transfer 107, 922–929](https://cfd.spb.ru/agarbaruk/doc/1985_Vogel-Eaton_Combined-heat-transfer-and-fluid-dynamic-measurements-downstream-of-a-backward-facing-step.pdf) describes the apparatus on p. 923, the reference inlet in Table 2 on p. 924, the reattachment length on p. 925 and the signed skin friction in Figure 10 on p. 927.

The model uses the earlier wide, isothermal approximation. The paper describes a 3.8 cm step and a 45 cm test section after the sidewall scoops. The code keeps the earlier 38.1 mm step height H. The model omits the scoops, transpiration apparatus and heating. It solves both sidewalls across a constant 450 mm span. The inlet is at the profile measurement location. The outlet is a modeling choice.

| Quantity | Setting |
| --- | --- |
| Inlet to step | 3.8 H |
| Downstream length | 25 H |
| Heights before and after the step | 4 H and 5 H |
| Area expansion ratio | 1.25 |
| Reference speed | 11.3 m/s |
| Kinematic viscosity | 1.537607 × 10⁻⁵ m²/s |
| Step Reynolds number | 28,000 |
| Reference reattachment | 6⅔ H, equivalent to 254 mm at the modeled H |

Distance x increases downstream from the step. Height y increases upward from the downstream floor. The spanwise coordinate z is zero at midspan. The step edge lies at x = 0 and y = H.

**No slip** fixes all three nodal velocity components to zero on the left and right, including shared inlet and outlet edges. Both patches remain physical SST walls. The turbulence inlet retains its original node set. **Wall** is the default and uses centroid Spalding traction with tangential velocity allowed. **Slip** uses BF3 impermeability without sidewall shear, SST wall distance or sidewall y⁺. The floor, vertical step, upstream bottom and ceiling use the original wall function in all three modes. Prepare a fresh case after switching modes. There is no center-plane boundary condition.

**Uniform** supplies a plug inlet, subject to side constraints. **Fitted** uses the earlier lower-wall velocity fit to the measured thickness and integral moments, mirrored at the ceiling. The reference speed is the free-stream value. Neither inlet is renormalized to force the same bulk flux. The uniform inlet values of turbulent kinetic energy k and specific dissipation rate ω come from spatial averages of the earlier k and reciprocal-ω estimates, with the mean reciprocal inverted. These are approximations. You can edit both values on **Boundary patches**.

## Mesh controls

**Globally symmetric** splits every brick into six tetrahedra and reflects their connectivity across the span. The **Coarse** and **Default** presets have 274,944 and 1,036,800 tetrahedra respectively. **Wide • 4.73M** generates 4,732,416 tetrahedra and 821,590 nodes using 38, 125 and 50 axial intervals, 8 and 32 vertical intervals and 96 spanwise intervals. This restores the archived counts with the current grading and inlet controls. The initial limit is five million tetrahedra. Change the three axial counts, vertical counts above and below the lip, and even spanwise count independently. **Preview grid** shows the brick edges before splitting. First heights are editable in metres. The floor starts at 0.30 H and the other walls at 0.12 H. The tetrahedron count updates before generation. Adjust the mesh limit if needed.

**Gmsh Delaunay** defaults to one layer on each physical wall. The nominal bulk size is 11.43 mm and the floor surface size is 7.62 mm. Each wall row sets the layer switch, actual requested first normal thickness, layer count and growth. Clear the switches for bare Delaunay. Use Gmsh 5 with the BoundaryLayer plugin for layers. Check the measured heights and coverage in the mesh report. The sharp corner and adjacent walls can compress layers.

**Target centroid y⁺** starts at 40. Change the target to see first-height suggestions. Click **Use suggested heights** to copy them, then generate again. The button preserves layer switches. For a wall-adjacent tetrahedron with a triangular wall face, the centroid is one quarter of its normal altitude from that face. The suggested thickness equals four times the target y⁺ times the kinematic viscosity divided by the estimated friction velocity. The friction velocity is the reference speed times the square root of half the magnitude of the skin-friction coefficient.

The estimate uses a recovered floor coefficient of 0.0024, an illustrative reversed-flow magnitude of 0.0011 and the measured upstream value of 0.00312 as a rough proxy for the remaining walls. The floor estimates are approximate readings of Figure 10. A single thickness cannot maintain a constant y⁺ through a zero-shear location. At the reference conditions and target 40, the suggestions are about 6.285 mm on the recovered floor and 5.512 mm on the other walls. Confirm the solved values on **Wall y⁺**. For slip sides, the other-wall height still sets the structured spanwise spacing.

## Live and saved reattachment

On **Solve & results**, select **Live reattachment** during or after solving. The default checkpoint interval is 100 iterations. To reopen a run, choose the folder containing `case.json` and `checkpoint.npz` using **Open running or saved step comparison…**.

The primary result is the last negative-to-positive zero crossing of area-averaged streamwise model shear on the downstream floor, with forward flow at the final sample. The viewer flags multiple crossings and leaves absent crossings blank. Inspect the curve if the flow is still changing. A dash means there is no confirmed crossing. Error is 100 times the ratio of the computed length to the reference length minus 100. Positive error means the computed bubble is longer.

The structured midspan result uses the two central strips. The Delaunay report clips triangles to a central band of ±0.125 H and streamwise bins of width 0.25 H. The full-width estimate uses the zero crossing of span-averaged shear. Centroid and wall velocity crossings are additional diagnostics. The wall y⁺ tab reports area-weighted means, ranges, centroid distances and area fractions for each patch. The viewer checks the saved side velocities for no-slip cases.

Each viewed checkpoint has a folder under `benchmark_live` containing `summary.json`, `reattachment.csv`, `floor_profiles.csv` and `wall_yplus.csv`. Intermediate reports are diagnostic until convergence is confirmed.

## Run an existing case

Launch with `bash launch.sh` or use `bash run_perf13.sh "$PROJECT" --gpu 1 --threads 16` from this release directory. PROJECT can be the folder containing model.case, the case file itself, or a previous resident SIMPLE run folder containing case.json. Use `--check` to validate without starting CUDA. Use `--outer` to override the iteration limit for this run.

PERF13 starts a fresh solve on the referenced mesh. Its output goes to a new solution_perf13_simple folder with a timestamp. Open **Open running or saved step comparison…** on Geometry and select that folder after the first checkpoint. The default interval is 100 iterations. An iteration limit without confirmed convergence gives exit code 3 and preserves the last checkpoint.

## Numerical settings

The bundled PERF13 driver uses FP32 global matrices and solution vectors, native pressure multigrid, and two host-prepared SIMPLE steps before GPU-resident updates. The archived step formulation scales lengths by the step height and velocities by the reference speed internally. The checkpoint retains the original mesh coordinates in metres. Velocity, turbulent kinetic energy, reciprocal frequency and eddy viscosity return to SI units. Pressure in the checkpoint is kinematic, in m²/s². The pressure report multiplies it by density for pascals.

PERF13 uses the earlier Bazilevs metric and Duffy quadrature. PERF10 uses the invariant metric and symmetric quadrature. For new wide step cases PERF13 defaults to local SIMPLE normalization, 0.99 pressure relaxation and 0.6 momentum damping. Explicit case values take precedence. The GUI supplies the velocity trace and common inlet turbulence settings. Check reattachment and convergence when comparing engines because the discretization and iteration settings can change the result.

## CUDA and memory

The solver Python environment requires NumPy, SciPy and Numba. Set LITESOLVE_SOLVER_PYTHON to override the command-line interpreter. The first solve requires a writable release directory, an NVIDIA driver, nvidia-smi, nvcc and a C++17 compiler with OpenMP. The binaries are cached under app/perf13/wall_sst/build. Select the physical GPU index with the GUI or --gpu. PERF13 prints the available memory before solving and saves a sampled peak in memory.json for its worker PID. The 200 ms samples can miss short peaks. A null value means the driver provided no usable samples.

The PERF10 no-slip adapter continues to set the free velocity indices in a private process. PERF13 applies the same constraints in its own driver. Neither changes the installed PERF10 sources.
