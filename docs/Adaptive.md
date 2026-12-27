# LiteSolve-A M6 — cumulative bulk refinement

GPL-3.0-only patch for the installed M5 application. Close the GUI before installing.

    python install.py --gui "$HOME/Downloads/LiteSolve-A"

No backend modifications. Stage 1 and M5 mesh generator unchanged. Stage 2 now accepts 1–10 **additional** refinements per batch (CLI retains `study_levels`, including starting mesh, 2–11). Select any completed row; choose factor, strategy and count; click Refine from selected mesh. If starting from an earlier row, new results branch from that row, and all earlier results are retained. Parent mesh identifies the actual comparison predecessor. Changing solver controls re-solves the chosen mesh and adds a resolve row before new refinements. This is mesh continuation, not checkpoint-based field interpolation; the solver starts each new mesh as in M5.

Each batch writes a new summary.json with the full cumulative history, referencing existing solution directories by absolute path. Keep prior result folders. Load saved bulk study can read M5 summaries and M6 cumulative summaries. Cross-section groups contain up to 3 adjacent historical rows with one overlapping row; common color scale within each group. Any solution remains selectable for 3D and ParaView.

The per-mesh cap (250,000 default, maximum 2,000,000), radial/axial division bounds, strict gate if enabled, invalid/nonfinite results, mass imbalance, and manual stop still apply. The requested count is a maximum subject to those limits, not a guarantee. Confirm the planned mesh counts before running. Darcy sensitivity is a diagnostic, not early termination.

Tested 12 controller/mesh tests (including simulated solver outputs for continuation, branching, settings changes; existing mesh generation tests). Qt/CUDA runtime not tested in this environment. No new numerical kernels. 
