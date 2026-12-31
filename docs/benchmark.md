# Pipe, Sudo and Choi benchmarks

For the [Vogel–Eaton step](step.md), see its mesh and reattachment guide. For the full-width Ahmed body, see [Ahmed body geometry, mesh and force comparison](ahmed.md).

## Existing installation

Extract the folder and run `bash launch.sh` from it. The launcher uses the existing LiteSolve GUI environment. Override the interpreter with `LITESOLVE_GUI_PYTHON=/path/to/python bash launch.sh`. Keep the previously configured solver folder, solver Python and Gmsh Python. The GUI runs alongside your previous version. Each scan creates a fresh project.

Select **Benchmarking → RANS benchmarks** and choose a case. The [laminar cases](laminar.md) have their own menu. Each benchmark has independent settings and results. Use **Compare saved run…** to open an earlier result of the same type directly. Select the run directory containing `case.json` and `checkpoint.npz`. Keep the prepared mesh at the path in the case file.

## Globally symmetric meshes

On **Geometry**, choose **Globally symmetric • graded O-grid** before scanning a pipe or Sudo bend. The standard Gmsh workflow remains the default for both. Choi uses **Globally symmetric • graded square**. The symmetric options use the solver Python environment with NumPy and SciPy. Gmsh is unnecessary for these grids.

1. On **Mesh controls**, enter a target centroid y⁺ and press **Use estimated first height**, or type directly into **First normal thickness [m]**. The editable value controls all walls. The target only updates the recommendation until you apply it. The first scan fills an empty field from the estimate.
2. Keep the default wall growth of 1.2 or adjust it. **Axial intervals per D** controls resolution along the duct. Circumferential divisions on the circular cases must be a multiple of eight. **Preview inlet grid** shows the actual triangulation and has zoom and save controls. The cell count appears before meshing. Change the cap if needed.
3. Generate the mesh. Review measured wall heights, centroid distances, quality and the reflection audit before preparing the case. A pressure, velocity or turbulence solution can still develop asymmetry on a mirrored grid.

| Default symmetric mesh | Target centroid y⁺ | First height (mm) | Axial intervals | Tetrahedra |
|---|---:|---:|---:|---:|
| 50D pipe at 88.9 mm and Re 100,000 | 100 | 7.499 | 300 | 345,600 |
| Sudo at Re 60,000 | 30 | 4.153 | 190 | 291,840 |
| Choi at Re 72,600 | 30 | 2.995 | 214 | 328,704 |

The circular grid has concentric rings graded from the wall, transition rows and a square core. The radial spacing compensates for the polygonal approximation of the wall. Choi grades inward from each wall with a uniform central region. The generator splits the swept triangular prisms into three tetrahedra each and reflects the connectivity, including the face diagonals. Both transverse reflection planes are checked for the straight pipe. For both bends the physical reflection plane is z = 0. The entire volume is solved. The mesh report checks the wall-normal height using four times the actual wall tetrahedron centroid distance. Curvature may change the measured height slightly.

## Live comparisons

On **Solve & results**, choose **Live Moody** for the pipe, **Live Sudo / Kim** for the circular bend, **Live Choi / Azore** for the square bend or **Live drag & lift** for the Ahmed body. You may open the viewer before the first checkpoint. The table or plots show the saved iteration and update as the solver writes new fields. **Follow new checkpoints** is on by default. Clear it to hold a view and use **Refresh now** for a single update. Closing the viewer leaves the solver running.

To join a job started in an earlier GUI, leave that GUI open. Launch this version separately, choose the matching benchmark and click **Follow a running benchmark…** on **Geometry**. Select the run directory printed after `OUTPUT` in the solver log. The viewer needs `case.json`, access to the prepared mesh, and a completed `checkpoint.npz`. No scan or new solve is needed.

For a new run, set **Benchmark checkpoint interval [iterations]** on **Physics & solver**. The default is 50 iterations, independent of the VTU interval. The viewer checks for new files every two seconds. It uses one separate CPU reader and skips intermediate saves when reports take longer than the checkpoint interval. Frequent saves increase disk activity and each report needs memory for the mesh and solution.

Live plots and tables are saved in `benchmark_live/` inside the run directory. Each report uses one complete checkpoint. Standard postprocessing files remain separate. Interim comparisons are diagnostic. A report is marked converged only when the solver provides a matching converged result for that iteration.

## Sudo 90° circular bend

1. Choose **Scan Sudo bend**. The diameter D is 104 mm and the centreline radius is 208 mm. The 5D upstream and 15D downstream legs follow our earlier computational setup. Flow enters along positive x and leaves along positive y. The vertical direction is z.
2. Start with GPU resident SIMPLE and centroid BF3. The bulk speed is 8.7 m/s at Reynolds number 60,000 and kinematic viscosity 1.508 × 10⁻⁵ m²/s. On scan, the inlet takes a radial one-seventh power profile, zero rim velocity, 5% turbulence intensity and a 0.07D length scale. The linear triangular inlet integral is normalized to the requested mean speed on the actual mesh. Startup follows the local centreline with the same radial shape. Reapply the initial Reynolds number on the boundary page after changing viscosity if needed. The inlet values on that page govern the solve.
3. Keep one velocity inlet, one zero-traction outlet and the three physical wall patches. You can group the walls. When all three use the same local surface size, the mesher computes distance analytically along both straights and the elbow. Different local wall sizes use the ordinary CAD field.
4. For the Gmsh option on **Mesh controls**, try a bulk size of 0.01733 m and local wall size of 0.0104 m. Enter 30 in **Target centroid y⁺**. Select all walls, set the first normal thickness to 0.004153 m, choose three layers and growth 1.2, then click **Apply layer settings to selection**. Confirm all three Layer on boxes are checked. Generate the mesh and inspect the measured heights. The layer plugin requires Gmsh 5. This is a starting mesh for testing.
5. Prepare, review and solve as usual. ParaView, history and **Integrate faces / patches** remain available. Select **Sudo / Kim decay and profiles** after a checkpoint has been written. Unconverged comparisons are marked diagnostic. Verify residuals, section flux variation and sensitivity to refinement before interpreting a result.

### First height estimate

The bulk speed Uᵦ and friction speed uτ are in m/s. The smooth-pipe Darcy friction factor f comes from Colebrook. Kinematic viscosity ν is in m²/s. For target centroid y⁺, the estimated friction speed is uτ = Uᵦ √(f/8). The corresponding distance from the wall to the adjacent tetrahedron centroid is y = y⁺ ν / uτ in metres. Use 4y as the starting wall-normal height. Surface h controls tangential size independently. The estimate does not change mesh settings. Local shear around the elbow and layer compression affect solved y⁺.

### Comparison method

Distance s starts at the bend exit and increases downstream. The report evaluates 37 cross-sections from 1D before bend entry to 14D downstream. It intersects the actual tetrahedra with each plane, including oblique bend cuts. It integrates the squared transverse velocity components over the area and divides by section area and squared measured inlet bulk speed. This dimensionless secondary-flow intensity is Iₛ. Its bend-exit value is I₀.

The normalized curve is Iₛ/I₀. The fit C exp(−β s/D) has a free amplitude C and decay coefficient β, both dimensionless. A least-squares fit of the natural log uses the same 1D, 2D, 5D and 10D stations for all datasets. Sudo gives I₀ ≈ 0.0496 and β ≈ 0.19132. The Kim RNG k–ε curve gives β ≈ 0.20851. Kim's normalized series is shown only on the normalized plot.

At 1D, 3D, 5D, 7D and 10D the second plot compares streamwise velocity divided by bulk speed on vertical centre diameters. The Kim profile series uses standard k–ε. The profile errors are root mean square errors in percent of bulk speed on 13 Sudo positions per station, 65 overall. No velocity extrapolation beyond the mesh is used.

The calculation includes the reconstructed BF3 wall bubble when a cut crosses a wall tetrahedron. The squared cubic field uses degree-six accurate quadrature. Physical cell velocities are used for DCC checkpoints. The reference values are approximate digitizations from the previous Sudo90 analysis, including Sudo et al. (1998), Fig. 9 and [Kim, Yadav & Kim (2014)](https://doi.org/10.1080/19942060.2014.11015509), Figs. 6 and 17. The inlet and straight-leg lengths are modeling choices. Editing the case does not rescale the experimental data.

Under `sudo_reports/it_XXXXXX` the application writes `decay.png`, `profiles.png`, `sections.csv`, `decay_fits.csv`, `matched_decay.csv`, `profiles.csv`, `matched.csv`, `rmse.csv` and `summary.json`. The command-line equivalent from the app folder is `python -m nodals_gui.sudo_report /path/to/run` using the solver interpreter.

## Choi 180° square U-bend

Choose **Scan Choi bend**. Keep one inlet, one zero-traction outlet and four physical wall patches, which may be grouped. The square side and hydraulic diameter D are 88.9 mm. The bend radius is 3.375D. The 1 m upstream and 0.4 m downstream legs reproduce the earlier LiteSolve setup. The inlet points along positive x and the outlet along negative x. The bend centre is at (0, −3.375D, 0).

The default bulk speed is 11.9291 m/s at a nominal Reynolds number of 72,600. The original three-component developed velocity profile comes from the previous 169-node square-duct inlet at iteration 1,500. The code interpolates the original inlet triangles, removes the small antisymmetric noise about z = 0 and zeros the wall-normal component at the rim. It normalizes all velocity components to the selected bulk flow on the actual inlet triangles and rotates the profile along the duct for startup. The older archived mesh delivered a slightly lower bulk Reynolds number of about 72,343. The turbulence inlet uses uniform k and ω from 5% intensity and a length scale of 0.07D, editable on the boundary page.

Open **Live Choi / Azore** during the solve. **Choi / Azore profiles** also produces a saved report after the solve. The five traverses lie at 0°, 45°, 90°, 135° and 180°. Each plot shows streamwise velocity in m/s versus distance from the inner wall in mm in the z = 0 plane. Velocity is projected onto the local tangent. The probe lines coincide with mesh edges where cubic BF3 face bubbles vanish. For assembled DCC the report averages the incident physical traces. The pressure differences are inlet minus outlet. Static pressure is area averaged and total pressure is weighted by signed volume flux using the end-face nodal fields.

Each station has 14 experimental markers, 70 in all. Errors are evaluated at those positions. The overall root mean square error uses all individual differences. Bias is LiteSolve minus Choi. Azore is interpolated only inside its digitized range. The CSV includes sample counts. The displayed reference curves stay fixed if you change the flow. Both the Choi markers and the separate Azore CFD curves are approximate digitizations from [Azore CFD, figures 4–8](https://www.azorecfd.com/resources/flow-through-180-degree-u-bend). The experimental work is by Choi, Moon and Yang. Azore used a different turbulence model and grid.

The standard report writes `profiles.png`, `profiles.csv`, `matched.csv`, `rmse.csv` and `summary.json` under `choi_reports/it_XXXXXX`. Run `python -m nodals_gui.choi_report /path/to/run` from the app folder for the same report. The reader expects a Choi case prepared by this version of LiteSolve-A.

## Optional assembled solver support

The default resident engine reads the prepared inlet directly. Existing assembled CPU/GPU solvers reconstruct it from named conditions. For these solvers only, close the old GUI and run the following once from the extracted folder.

```bash
python3 tools/enable_sudo_assembled.py --solver-root "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
```

The script checks the old adapter against the beta version, saves a backup and updates only `unified/ports_normal.py` in the chosen solver. Use the same command with `--restore` to undo it. It supports upgrades from the beta and Sudo versions. Fresh installations from this source already include both profiles. Case preparation rejects a missing assembled inlet adapter before solving.

## Enayet 90° bend

Open the [Enayet guide](enayet.md) for wall height, core refinement, inlet transfer and 75° comparisons against the Enayet measurements and commercial code public data.

## Turbulent pipe (500D)

[Open the 500D pipe guide](pipe_500d.md) for the graded O-grid, 50 m/s plug inlet, physical τ floor, and full-length and 50D checks against Moody. The full-length report also uses a 21,744 Pa target from commercial code public data.

## Turbulent pipe, 50D

Choose the 50D pipe, set diameter and initial Reynolds number, scan, mesh and solve. The same y⁺ calculator uses a default target of 100 here. On **Solve & results**, select **Moody / section pressure errors** for signed Darcy-factor errors against the smooth-pipe Colebrook relation. Area-averaged pressures use exact linear tetrahedron cuts at 1–8D, 10–18D, 20–28D, 30–38D and 40–48D. The final 2D are excluded. The existing resident continuity denominator adjustment remains specific to this pipe.

## Checks

Run `python tools/verify_beta.py` with NumPy, SciPy, Matplotlib and a C++17 compiler. The end-to-end mesh test additionally uses Gmsh. It uses an analytic test field to exercise the reports. A full GPU convergence study is separate.
