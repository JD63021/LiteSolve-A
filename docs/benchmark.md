# LiteSolve-A Unified M5: Benchmarking

Install on top of the working M4.1 installation. No compilation, CUDA changes, or change to the Adaptive workspace. Close the GUI before installing.

```bash
cd "$HOME/Downloads"
unzip -o LiteSolve-A_Unified_M5.zip
"$HOME/litesolve-gui-venv/bin/python" LiteSolve-A_Unified_M5/install.py \
    --target "$HOME/Downloads/LiteSolve-A_Unified" \
    --solver-root "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
cd "$HOME/Downloads/LiteSolve-A_Unified"
QT_QPA_PLATFORM=xcb "$HOME/litesolve-gui-venv/bin/python" -m nodals_gui
```

Choose **Benchmarking** from the workflow home. The benchmark registry currently contains a smooth circular turbulent pipe, axis z and length fixed at 50D. The diameter, initial Reynolds number, fluid properties and inlet BC are editable. Default D=0.0889 m, initial Re=100000, nu=1.460735e-5 m²/s, density=1 kg/m³. The initial inlet defaults are intensity 5% and length scale 0.07D. After scanning, the boundary page values are authoritative; the apply-initial-Re button explicitly resets inlet velocity and turbulence conditions. The default solver is GPU resident PERF10 SIMPLE / BF3 / centroid k-tau SST, with max 2000 outer iterations, field change tolerance 0.001, global residual tolerance 0.01. Other steady RANS options remain selectable subject to their normal limitations.

## Mesh

Generate a Gmsh cylinder, assign physical inlet/outlet/walls, then specify bulk h, surface h, local refinement and optional layers exactly as in the normal workflow. The first layer height is blank initially and no layer is enabled. The y+ advisory computes the smooth-pipe Darcy factor f from Colebrook and friction velocity u_tau=Ub sqrt(f/8). The requested centroid distance is y=(30 to 300) nu/u_tau. The ideal wall-face tetrahedron has normal vertex height 4y; this is an *indicative* first cell height, not a guaranteed Gmsh prism or hybrid-layer thickness. Inspect actual mesh centroid distances and computed y+ after solving. Gmsh 5 with the BoundaryLayer plugin API is still required for real inserted 3D layers; bulk meshing remains possible with Gmsh 4.

## Postprocessing

Use **Moody / section pressure errors** on Solve & Results, or **Moody report for saved benchmark**. The existing face pressure/traction integration remains available. The worker integrates continuous P1 nodal pressure exactly over each planar intersection with the tetrahedral mesh, including planes aligned with mesh faces. The report uses the area mean at each endpoint, with physical pressure = density * kinematic pressure. Windows: 1–8D, 10–18D, 20–28D, 30–38D, 40–48D. Darcy f_CFD = DeltaP/(0.5 rho Ub² DeltaL/D). The smooth reference uses measured inlet flux divided by the actual meshed inlet area and nominal D; the early windows can include entrance development. Errors are signed, 100*(DeltaP_CFD/DeltaP_reference - 1). The 48–50D outlet region is excluded. Unconverged checkpoints are labelled diagnostic only. Files: moody_sections.json, moody_sections.csv, moody_stations.csv, moody.log. These reports work on unstructured tetrahedral meshes; no old section_nodes arrays are needed.

## Residual normalization

Only explicitly tagged 50D resident cases use a continuity denominator max(initial continuity norm, L2 of assembled inlet flux load). This prevents division by a near-zero initial continuity residual for a uniform plug. Momentum scaling and all native operations are unchanged; the coupled solver can also use this scale for its existing row weighting. Existing non-benchmark PERF10 cases keep their old denominators. A backup contains the old resident Python runner. The installer refuses unrecognized M4.1 source anchors and does not rebuild native libraries.

## Verification and limitations

14 new unit tests and 29 earlier mesh/surface tests passed here. These include exact analytic pressure integrations on structured and nonaligned slices, pressure-gauge invariance, reference Darcy relation, file output and rejection of mismatched mesh and patch assignments. The live Qt GUI, Gmsh 5 layer plugin and a complete new benchmark CFD run have not been executed in this environment. The benchmark is steady, smooth, incompressible, with one inlet and outlet and zero outlet traction. Additional benchmarks can be added to the registry and workflow as separate definitions.
