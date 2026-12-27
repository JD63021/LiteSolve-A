# LiteSolve-A | v0.1.0-beta

An open-source CFD workbench built around NodalS-lite. LiteSolve-A provides an editable stepwise workflow, an expert interface, a benchmarking workspace and a separate adaptive mesh-study workspace.

## Features

- Stabilized P1/P1 tetrahedral finite elements for incompressible laminar and k–tau SST RANS flow.
- OpenMP CPU and NVIDIA CUDA GPU solvers: SIMPLE, coupled FGMRES with SIMPLE or PCD-based preconditioning, and fast BDF1/BDF2 laminar flow with monolithic AMG.
- GPU-resident PERF10 segregated and coupled SIMPLE for centroid BF3 RANS; BF3 and pointwise-impermeable DCC in the assembled RANS solvers.
- Gmsh CAD meshing (including Gmsh 5 boundary layers), custom tetrahedral meshes, independent named boundary groups, pressure/traction integration, residual monitoring and ParaView export.

## Benchmarking

The first benchmark is turbulent flow through a smooth circular pipe of length 50D. Set diameter and Reynolds number, select the meshing parameters and solve. The default is GPU-resident segregated SIMPLE. The interface recommends first-layer heights for target centroid y+ values of 30–300, with a starting target near 100. It reports the pressure drop and signed Darcy friction-factor error against the smooth-pipe Colebrook relation over 1–8D, 10–18D, 20–28D, 30–38D and 40–48D. CSV reports and the existing surface-force tools are available.

**Use a smoothly graded mesh**, and verify the achieved wall-centroid y+ and sensitivity to mesh refinement. A good y+ alone does not establish grid independence.

## Install and launch

Linux, Python, a C++17/OpenMP compiler, Git, and an NVIDIA GPU with the CUDA toolkit for the complete beta build. Gmsh 5 with the boundary-layer plugin is required for 3D layer insertion; Gmsh 4 can generate ordinary tetrahedral meshes. Install ParaView separately for external visualization.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export NVCC=/usr/local/cuda/bin/nvcc  # adjust to your toolkit
export CUDA_ARCH=sm_86              # adjust to your GPU
.venv/bin/python tools/install_beta.py --gpu 0 --threads 8
```

Use the launch command and solver paths printed by the installer. Existing installations are not overwritten. For the previously installed M5.2 application, no rebuild is required. A separate Gmsh 5 Python environment can be selected in the Geometry page. See [installation details](docs/install.md).

## License

GPL-3.0 beta distribution; inherited Apache-2.0 NodalS and MIT component notices are retained. External tools and libraries retain their respective licenses. See [license and source provenance](licenses/PROVENANCE.md).
