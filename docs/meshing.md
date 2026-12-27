# LiteSolve-A Unified M5.2

Generated circular pipes now use exact in-domain radial and planar distances for local surface sizing. This removes axial dependence caused by the sampled Distance field. Other CAD imports still use the previous sampled field. The existing Threshold sizes and transition distances are retained for a controlled A/B test. Boundary-layer insertion, conversion, solver and benchmark logic are unchanged.

After meshing, inspect `mesh.log` for `LOCAL_SIZE_FIELD` and `PIPE_WALL_AXIAL_AUDIT`. The CSV `axial_wall_mesh.csv` contains half-diameter axial bins of wall triangle mean edge length and the adjacent tetrahedron centroid distance (actual planar face normal). This is a mesh diagnostic, not a computed y+ distribution.

Install with the existing GUI Python: `python install.py --target ~/Downloads/LiteSolve-A_Unified`. Close the GUI first. The installer checks the known M3 mesher hash, tests the new module and backs up the old one. Regenerate the mesh before solving.

The unit tests evaluate the analytical expression, check Gmsh API calls with a stub, check unchanged settings for h=0 and general CAD, and verify the axial audit. Live Gmsh 5 generation and CFD are not tested in this environment.
