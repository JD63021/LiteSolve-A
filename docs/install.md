# Installation details

This source tree adds a Sudo bend to Unified M5.2. The new installation script reproduces the previous sequence in an isolated directory using pinned upstream source, not compiled libraries. Its default prefix is `~/LiteSolve-A-beta-runtime`; it refuses to overwrite an existing prefix. A fresh GPU build requires network access to GitHub and a suitable NVIDIA CUDA installation. Configure `NVCC` and `CUDA_ARCH` for your system. The installer runs the original native test gates, including both resident smoke tests. A full fresh native rebuild has not been executed in the release-preparation environment.

The GUI and solver may use different Python environments. For example:

```bash
python tools/install_beta.py --gui-python "$HOME/litesolve-gui-venv/bin/python" \
  --solver-python "$HOME/miniconda3/bin/python" --gpu 1 --threads 16
```

Launch the installed application from `<prefix>/app` with the GUI interpreter:

```bash
QT_QPA_PLATFORM=xcb python -m nodals_gui
```

In the Geometry page select `<prefix>/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite` as Unified NodalS solver folder, select your solver Python, and choose a writable results parent directory. For the optional retained Adaptive workspace, select `<prefix>/NodalS_MultiPort` as the MultiPort solver. The assembled backends support a wider set of patch conditions than the resident BF3 path. The resident path currently requires zero outlet traction and a common inlet turbulence condition; it uses centroid wall sampling. Adaptive is a separate legacy workflow, not the new unified automatic refinement backend.

For Gmsh 5 use an interpreter with NumPy and SciPy and the Gmsh 5 development API including `gmsh.plugin.setNumbers`. The GUI Python need not be the mesher Python. The stable Gmsh package from pip may be Gmsh 4 and supports ordinary meshing, not this layer plugin path. Use the actual first normal thickness recommended by the benchmark estimator and enable the Layer on checkbox before generating.

Existing M5.2 installations support the resident bend without changes. For the assembled bend, see [the benchmark guide](benchmark.md). Set `cd app` within this source checkout and launch with your existing GUI interpreter, then select your already-installed Unified solver and MultiPort folders. Do not run an old milestone installer over a newer installation.

The release preparation executed the headless GUI/mesh/postprocessing contract suite and both resident host algebra tests. To rerun them:

```bash
python tools/verify_beta.py
```

Separate regression scripts and original native test suites are provided in `solver_overlays` and `tools`. Reports in those directories refer to the individual development milestones. Numerical verification does not certify arbitrary geometry or mesh independence.
