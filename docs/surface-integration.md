# LiteSolve-A Unified M2

GPL-3.0-or-later GUI update for installed Unified M1. Existing validated CFD backends, legacy launcher and Adaptive workflow are not changed. Close GUI before installing.

    cd "$HOME/Downloads"
    unzip LiteSolve-A_Unified_M2.zip
    "$HOME/litesolve-gui-venv/bin/python" LiteSolve-A_Unified_M2/install.py --target "$HOME/Downloads/LiteSolve-A_Unified"
    cd "$HOME/Downloads/LiteSolve-A_Unified"
    QT_QPA_PLATFORM=xcb "$HOME/litesolve-gui-venv/bin/python" -m nodals_gui

The installer runs staged tests and backs up all replaced files before installing. The solver Python and mesher Python still use the paths chosen on Geometry.

## Editable mesh

The verified pipe option deliberately loads an immutable benchmark mesh. On Geometry or Mesh controls, choose the new **Remesh verified pipe with Gmsh (new project)** button. This creates the same nominal cylinder dimensions from the selected laminar/RANS reference, presets inlet/outlet conditions, and keeps the previous project intact. For a new CAD case, scan the CAD first. For imported MSH/NPZ, sizing remains disabled: it is already a mesh, not CAD.

On Mesh controls:

1. Set Bulk tetra size, e.g. 0.25 m for the 1 m laminar pipe. Generate without layers first if testing Gmsh itself.
2. For internal refinement, enable the box and choose min/max coordinates and box size; the pipe button presets a central region. The box and face sizing fields independently refine the bulk mesh.
3. Select one wall or multiple walls (Ctrl/Shift or Select all walls), enter first layer height, layer count, growth ratio, then **Apply layer settings to selection**. You can also double-click the individual wall cells and check Layer on. The layer count now goes to Gmsh 5 as NumExactLayers, and the geometric sum of heights goes to Thickness. Local surface h can be applied separately on any selected CAD face, including inlets/outlets.
4. Generate/regenerate mesh. Changes invalidate a prepared case until you regenerate and prepare again. Open the mesh in ParaView or view mesh_report.json. Mesh report stores requested sizing/layers, realized centroid distance, parent counts, quality, and coverage of selected layer faces.

Use your Gmsh 5-enabled interpreter for real 3D layers. Count/height are mesher requests, not proven exact realized layer counts. Multiple differing specs still use experimental successive plugin calls. Live Gmsh 5 was not available locally; the plugin calls were regression-tested with a mock API. No silent substitution of isotropic refinement for boundary layers. A remesh need not preserve the old mesh's topology. Exact frozen-wall refinement is deferred to Adaptive.

## Pressure and traction on any exterior boundary surface

After a converged run, the optional automatic surface integration creates surface_integrals.csv and surface_integrals.json. Click **Integrate faces / patches**. You can also choose **Integrate saved run** and select a run directory with case.json and checkpoint.npz, including your earlier M1 pipe. No new solve is required.

Choose individual original geometry faces or grouped BCs; selecting both scopes at once is disallowed to avoid double counting. Ctrl/Shift-select any subset; the panel reports combined area, area-mean pressure (Pa), scalar pressure integral (Pa m²), Fx/Fy/Fz (N) and area-mean traction tx/ty/tz (Pa). Select method: direct wall-model-aware traction, weak reaction recovery, raw resolved stress, or pressure-only force. CSV includes all methods and both scopes; selected CSV includes chosen method and combined total.

### Conventions and limitations

- Force is fluid on boundary, using outward fluid normal n. With solved kinematic pressure p, density rho and effective kinematic viscosity nu_e, the raw traction is rho[p n - nu_e (grad U + grad U^T - 2/3 div(U) I)n]. Pressure is converted to Pa with rho. Pressure integral is scalar; pressure force is a separate vector. No momentum-flux term is included.
- For a RANS wall function, direct total force is the normal resolved stress plus the actually modeled centroid Spalding tangential shear (not unresolved resolved viscous wall shear). The raw resolved method remains available for comparison. DCC uses the saved corrected cellwise field. BF3 uses the full corrected cubic basis, not just the displayed P1 field. RANS pressure is the solved pressure convention of the backend; no separate turbulence isotropic correction is added.
- Weak reaction is a local face-bubble weak residual estimate. It includes advection, BDF acceleration where applicable, viscous/pressure terms and SUPG/grad-div, with higher quadrature. It is NOT a unique exact global algebraic Dirichlet reaction. DCC interior numerical interface terms are not included in that recovery. On wall-function patches the recovered normal force is combined with the actual modeled tangential shear. For exact discrete forces at a constrained boundary, a separate constraint-reaction derivation/implementation is needed. The direct traction is available on all exterior faces. Internal cuts or arbitrary planes are not included.
- Integration uses the final saved checkpoint, not all transient snapshots. Non-converged checkpoints are labelled as such; no failed solve is relabelled converged. Only the validated invariant Bazilevs/centroid variants are supported by this recovery. Outlet pressure target is a natural traction condition; measured static pressure is not forcibly substituted with that target.
- New prepared meshes are versioned and retain their individual face map so remeshing or regrouping does not change a previously solved surface identity. For old M1 runs, current raw face identities are recovered only if they match the solved mesh and BC groups; otherwise only BC-group integrals can be reported. A mismatched saved checkpoint and mesh is rejected.

CLI (if needed, works without Qt):

    cd "$HOME/Downloads/LiteSolve-A_Unified"
    "$HOME/miniconda3/bin/python" -m nodals_gui.unified_surface /absolute/path/to/run_directory

Use the solver Python you actually selected if it differs from miniconda3.
