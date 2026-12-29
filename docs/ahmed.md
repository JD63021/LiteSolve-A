# Ahmed body at 25°

Open **Benchmarking → RANS benchmarks → Ahmed body • 25° rear slant**. Choose a mesh and click **Scan / load Ahmed body**. The default is the full-width Gmsh mesh without inflation layers. The solver opens on GPU-resident SIMPLE. Resident FGMRES with SIMPLE is also available. Both keep the tunnel slip patches and use BF3 with centroid k–τ SST.

## Mesh choices

**Gmsh Delaunay** uses the earlier A5 geometry and regional size fields at scale 1.5. The historical run had 246,814 tetrahedra. Gmsh versions and settings can change the count. On **Mesh controls**, start with these defaults and click **Generate / regenerate mesh**.

| Region | Target size in metres | Placement |
| --- | ---: | --- |
| Body | 0.00975 | One distance field over all body surfaces |
| Ground gap | 0.016 | Underbody and adjacent floor |
| Wake | 0.0645 | Rear slant to 2 m downstream of the base |
| Far field | 0.28 | Maximum size across the tunnel |

The smallest active target applies where regions overlap. A zero in a face row retains the preset. The regional sizes do not prescribe the first wall-normal height. The original A5 median wall-to-centroid distance was 2.99 mm. Check the new mesh's actual body distances in **Mesh controls** or the five quantiles in `mesh_report.json`.

**Original A8** loads the archived 613,056 tetrahedra, 121,544 vertices, named patches and initial velocity. This was the A5 mesh with conforming interior edge bisection. The refinement protected boundary-adjacent cells, a collar around the body and the full underbody gap. The wake and remaining interior used edge-length ratios of 0.55 and 0.75 respectively. This mesh is fixed. Proceed directly to review after checking the boundary conditions.

For a new mesh, LiteSolve-A interpolates the archived starting velocity from the original A5 vertices. Both options scale the starting velocity with the selected inlet speed and start fresh pressure and turbulence fields. The solver uses the current resident settings. An earlier adaptive wall-sampling run on the same geometry can give different forces.

## Optional layer trial

Start a second project by scanning the editable Gmsh case again. On **Mesh controls**, click **Select body only**, enter the desired first normal thickness, number of layers and growth, then click **Apply layer settings to selection** and regenerate. The inactive trial values are 0.001 m, one layer and growth 1.2. Gmsh 5 with its BoundaryLayer plugin is required for this option. The floor remains separate. Check coverage, compressed heights and measured tet-centroid distances before solving.

## Reference setup

The body is 1.044 m long, 0.389 m wide and 0.288 m high. The rounded nose has a 0.1 m radius. The 0.222 m rear slant is measured along the inclined surface. The ground clearance is 0.05 m. The historical model omits supports. The base is at x = 0 m. Air flows in the positive x direction and z points up.

The full tunnel extends from x = −6.5 to 8.5 m, from y = −0.935 to 0.935 m and from z = 0 to 1.4 m. Both sides, the ceiling and the ground upstream of x = −3.4 m are impermeable slip patches. The remaining ground and all body surfaces use physical wall functions. There is no symmetry plane.

The uniform inlet defaults to 40 m/s, turbulent kinetic energy 0.24 m²/s² and specific dissipation rate 44.3664 s⁻¹. Air density is 1.225 kg/m³ and kinematic viscosity is 1.5 × 10⁻⁵ m²/s. The length-based Reynolds number is 2.784 million. Outlet gauge pressure is zero.

## Live results

Click **Live drag & lift** during or after a solve. To view another run, select the run folder containing `case.json` and `checkpoint.npz` using **Compare saved Ahmed run…**. The default checkpoint interval is 50 iterations. Reduce it on **Physics & solver** for closer observation of oscillations. The graph connects checkpoints the viewer actually read. It cannot recreate overwritten intermediate fields.

The force calculation integrates pressure and deviatoric viscous normal stress plus the modeled tangential wall shear on all seven body patches. It excludes the floor and tunnel. The drag coefficient CD uses the downstream force and the lift coefficient CL uses the upward force. Both are divided by half the air density times the squared inlet speed times the frontal area of 0.112032 m². The displayed error is 100 × (CFD coefficient / experimental coefficient − 1). Positive error means overprediction. The reported body y⁺ is area-weighted.

[Meile et al., CFD Letters 3(1), 2011, Figure 4a](https://www.akademiabaru.com/doc/CFDLV3_N1_P32_39.pdf) reports experimental CD = 0.299 and CL = 0.345 at 25° slant, zero yaw and Reynolds number 2.78 million. This comparison keeps the previous simplified numerical tunnel. The experimental coefficients remain fixed if you edit inlet conditions.

The viewer saves `summary.json`, `drag_lift.csv` and `body_patches.csv` in each viewed iteration folder under `benchmark_live`. The usual **Integrate faces / patches** action remains available for detailed surface and reaction estimates. The live benchmark uses the direct force convention.

## Verification

The host checks cover the archived mesh, patch masks, analytic pressure loads, force normalization and checkpoint identity. The GUI was exercised with synthetic checkpoint fields. CUDA convergence and the effect of wall layers on oscillations require a solver run on the target GPU.
