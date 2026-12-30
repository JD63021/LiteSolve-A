# VMFL003 • Turbulent flow through a 500D pipe

The benchmark uses the [ANSYS Fluid Dynamics Verification Manual, VMFL003](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/fbu_vm/Hlp_VMFL003.html) dimensions, fluid and inlet speed. LiteSolve-A solves the full three-dimensional pipe with its own k–τ SST model and centroid wall law. The Fluent verification case uses an axisymmetric domain and standard k–ε.

## Run on Ubuntu

From the extracted directory, open the benchmark directly.

```bash
bash run_vmfl003.sh --gui
```

This also appears under **Benchmarking → RANS benchmarks → VMFL003** in the regular launcher. Click **Scan benchmark pipe**, review physics and boundaries, then **Generate / regenerate mesh → Prepare editable case → Start solve**. Open **Live Moody** to monitor checkpoints, or **Moody / section pressure errors** for a saved report. A previous run can be opened from Geometry. Saved grids stay separate from the 50D pipe.

To start a fresh solve without the GUI, use the packaged PERF13 solver.

```bash
bash run_vmfl003.sh --gpu 0 --threads 16 --sectors 24 --axial 4
```

The solver needs a CUDA-capable NVIDIA GPU, nvcc, g++, and the existing LiteSolve Python environment with NumPy, SciPy and Numba. The shell script looks for the solver Python under `$HOME/miniconda3/bin/python` and falls back to `python3`. Set `LITESOLVE_SOLVER_PYTHON` to override it. Set `LITESOLVE_GUI_PYTHON` for the Qt launcher. The default case uses the bundled solver and mesh generator. Other solver choices in the GUI use the existing unified installation.

| Option | Effect |
|---|---|
| `--plan` | Show estimated size and reference values only |
| `--check` | Create a new project and validate the complete mesh and case without starting CUDA |
| `--sectors 32 --axial 4` | Use 32 divisions around the pipe and four axial intervals per D |
| `--yplus 20` or `--first 0.00039185804` | Choose a centroid target or enter the first wall-normal height in metres |
| `--growth 1.2 --cap 2500000` | Set growth of wall rings and maximum tetrahedra |
| `--tau-min 1e-12` | Set the minimum reciprocal frequency in physical seconds |
| `--outer 5000 --checkpoint 50 --vtu 500` | Set the iteration cap and output intervals |
| `--root "/path/to/results"` | Set the parent for a new project |
| `--report "/path/to/run"` | Recompute the comparison from case.json and checkpoint.npz |

The check command prints the project path. To solve that same prepared mesh, use `bash run_perf13.sh "/path/to/project" --gpu 0 --threads 16`. The first solve compiles CUDA libraries inside this release. Select GPU 1 by changing the index. New projects default to `~/Downloads/LiteSolve-A_Unified_results/`.

## Physics and mesh

| Parameter | Default |
|---|---|
| Nominal D and L | 4 mm and 2 m |
| Air density and dynamic viscosity | 1.225 kg/m³ and 1.7894 × 10⁻⁵ Pa·s |
| Kinematic viscosity | 1.46073469388 × 10⁻⁵ m²/s |
| Inlet | Uniform axial velocity 50 m/s, including the rim |
| Outlet | 0 Pa gauge traction |
| Reynolds number | 13,691.74 |
| Inlet turbulence | LiteSolve defaults of 5% intensity and 0.07D length, giving k = 9.375 m²/s² and ω ≈ 19,965 s⁻¹ |
| Solver | Steady BF3 centroid k–τ SST, PERF13 FP32 SIMPLE |
| τ floor | 10⁻¹² s, editable in Physics & solver |
| Stopping tolerances | 10⁻⁴ outer change and 10⁻³ global residual |

The mirrored O-grid has concentric graded rings around a square core. Each swept triangular prism splits into three conforming tetrahedra. The mesh has 24 circumferential divisions, two wall rings, one transition row, 2,000 axial intervals, 242,121 nodes and 1,296,000 tetrahedra. The generator checks reflection symmetry, volumes and actual wall heights. Circumferential divisions must be multiples of eight.

The initial height estimate uses h₁ = 4y⁺ν/uτ and uτ = U√(f/8). The default y⁺ of 20 gives h₁ ≈ 0.39186 mm. This puts the first centroid in the buffer layer and allows two graded rings at 1.2 growth. Check solved y⁺ and repeat with a different height before interpreting accuracy. A larger height can leave room for a single wall ring. The grid preview shows the inlet triangles.

PERF13 scales lengths by D and velocities by the inlet speed. The time unit is 8 × 10⁻⁵ s, so a physical τ floor of 10⁻¹² s appears in the solver as 1.25 × 10⁻⁸. The inlet continuity reference is scaled with U D². Checkpoints store physical coordinates, velocities and kinematic pressure. The logs identify the τ floor in both systems.

## Pressure comparison

The report integrates the linear nodal static pressure over the actual triangular faces at 0, 50, …, 500D and multiplies the kinematic pressure by density. The outlet uses the solved pressure on the outlet face. The full drop is the inlet mean minus the outlet mean. Each of the ten additional rows uses adjacent planes. The first 50D includes the developing region. No entrance correction is subtracted.

For the smooth Moody reference, LiteSolve computes the Darcy factor from the Colebrook equation at the measured inlet bulk speed. Each reference drop equals f (Δx/D) ρU²/2. Signed error is 100 (Δp CFD / Δp reference − 1). A positive value means more pressure loss than predicted.

| Reference at the prescribed inlet | Value |
|---|---:|
| Darcy f | 0.02845870 |
| Smooth Colebrook over 500D | 21,788.70 Pa |
| Smooth Colebrook per 50D | 2,178.87 Pa |
| Published VMFL003 full-length target | 21,744 Pa |

ANSYS gives a single target for the whole pipe. The report keeps this separate from the calculated smooth Colebrook comparison. All values in the reference table are independent of a LiteSolve simulation.

The terminal prints the run directory after `OUTPUT`. PERF13 writes the following there at the end of a solve.

- `moody_sections.csv` contains one total row and ten nonoverlapping interval rows. Sum only rows marked `section`.
- `moody_stations.csv` contains 11 area-averaged static pressures and areas.
- `moody_sections.json` includes both reference errors, the sum of the ten drops minus the full drop, convergence state, inlet flow and reported y⁺.
- `benchmark_live/` holds separate reports when the live viewer is open.

Interim or iteration-limited results are marked diagnostic. Check convergence, outlet flux error and mesh sensitivity. The supplied tests use prescribed pressure fields and exercise the report independently of CUDA.
