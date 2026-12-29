# Short-pipe MMS convergence

Run `bash launch.sh` and choose **Benchmarking → Laminar benchmarks → Hagen–Poiseuille • MMS convergence**. The 50-diameter pressure-drop benchmark is still a separate case.

## Run a series

1. **Mesh series** shows all projected cell and node counts. Use **View CPU example** to see a completed study immediately. For a new study, choose the fluid properties, length, base resolution and number of levels.
2. On **Solver & launch**, choose GPU or CPU, confirm the existing Stage 1 solver and Python paths, then select **Run mesh series**. The default backend is GPU 1. The solver uses the assembled stabilized P1/P1 discretization and FGMRES with full SIMPLE preconditioning.
3. **Convergence** shows one row after each converged solve. The dashed order 2 and 1.5 lines are visual references. The two measured orders come from the computed errors. Choose a level to open its VTU in ParaView.
4. **Diagnostics** shows the relative errors, pressure offset, iteration count and last residuals for each level. The chart tracks the current level. To reopen a study, select its parent `pipe_mms_…` folder with **Open study**.

The terminal entry point uses the same study runner. The second command is a small CPU test.

```bash
bash run_pipe_mms.sh --gpu 1 --levels 4
bash run_pipe_mms.sh --backend cpu --threads 4 --levels 2
```

Use `bash run_pipe_mms.sh --help` for the remaining inputs. The solver Python defaults to `$HOME/miniconda3/bin/python` and can be set with `LITESOLVE_SOLVER_PYTHON`. Pass `--solver-root` for a custom Stage 1 installation. Start studies through this runner or the MMS workspace. The normal pipe launcher uses different boundary data.

## Reference problem

This method of manufactured solutions (MMS) test uses an exact steady solution with zero volumetric forcing. The pressure gradient balances viscous diffusion. No turbulence model is active.

| Quantity | Meaning | Default |
| --- | --- | ---: |
| D | Pipe diameter | 0.1 m |
| L | Pipe length | 2D = 0.2 m |
| Re | Reynolds number based on mean speed and diameter | 20 |
| ν | Kinematic viscosity | 0.001 m²/s |
| ρ | Density | 1 kg/m³ |
| U | Analytical mean axial speed, Re ν/D | 0.2 m/s |

Coordinates x and y in metres are transverse to the pipe. The radial distance r = √(x² + y²) is measured from its axis. The axial coordinate z in metres runs from the inlet at 0 to the outlet at L.

- Exact velocity in m/s has zero transverse components and axial component 2U[1 − 4r²/D²].
- Exact pressure in Pa is 32ρνU(L − z)/D². With the defaults, the centreline speed is 0.4 m/s and the end-to-end pressure drop is 0.128 Pa.
- The inlet receives the exact nodal parabola without a discrete flux rescaling. A coarse polygonal inlet can therefore have a different discrete mean. The reference stays fixed throughout the series.
- Wall nodes on the circle have zero velocity. The symmetric viscous stress at the outlet has a nonzero tangential component. With zero outlet pressure, the traction in Pa is −16ρνU(x, y, 0)/D². The solver integrates the corresponding linear traction against the linear face basis. Using zero total traction would perturb the exact solution close to the outlet.

## Mesh and error definitions

The base mesh is a mirrored O-grid split into conforming tetrahedra. A cross-section factor of one gives eight angular sectors. Each level doubles the number of sectors, rings, transition rows, core subdivisions and axial intervals. Wall points stay on the circle. Each regenerated mesh has eight times as many tetrahedra. The mesh family includes the geometric approximation of the curved wall by flat faces.

Let N be the number of tetrahedra and h the nominal spacing in metres. The study uses h = [πD²L/(4N)]^(1/3), which halves each level. The CSV also reports the actual mesh volume and maximum edge length. The default cap is 500,000 tetrahedra per mesh. A fifth default level would require 1,966,080 tetrahedra.

Let Ω be the current meshed volume, V its volume in m³, u and p the exact fields and uₕ and pₕ the computed linear finite-element fields. The numerical pressure is converted from kinematic units to Pa before comparison.

- Pressure offset c = ∫Ω (pₕ − p) dV / V, in Pa. One constant is removed over the entire mesh.
- Velocity error Eᵤ = [∫Ω |uₕ − u|² dV]^(1/2), in m^(5/2)/s, including all three velocity components.
- Shifted pressure error Eₚ = [∫Ω (pₕ − p − c)² dV]^(1/2), in Pa m^(3/2).
- Relative errors divide by the corresponding exact L² norm. The pressure denominator uses exact pressure minus its volume mean.
- For either absolute error E, the order between consecutive coarse and fine levels is log(E_coarse / E_fine) / log(h_coarse / h_fine). The first level has no order.

The integrator uses exact tetrahedral polynomial moments through degree four. This captures the quadratic profile inside each element even if nodal errors vanish. The study retains the pressure offset so the effect of the shift is visible.

## Recorded CPU example

The [example folder](../examples/pipe_mms_cpu) contains the measured summary, convergence plot, iteration histories and four final VTUs. All four levels converged in 10 iterations at a residual and change tolerance of 10⁻⁸. The linear tolerance was 10⁻⁴ and relaxation was 0.9.

| Tetrahedra | Velocity L² | Order | Shifted pressure L² | Order |
| ---: | ---: | ---: | ---: | ---: |
| 480 | 1.47606e-3 | — | 1.62667e-4 | — |
| 3,840 | 4.19777e-4 | 1.814 | 6.55243e-5 | 1.312 |
| 30,720 | 1.08938e-4 | 1.946 | 2.41405e-5 | 1.441 |
| 245,760 | 2.76237e-5 | 1.980 | 8.55883e-6 | 1.496 |

The measured slopes describe this mesh family. Coarse-grid pressure rates can differ from the fine-grid trend.

## Saved results

Every study has a separate folder. Each level runs in a fresh process to release solver memory before the next mesh. The top-level `convergence.csv` and `summary.json` update after each completed solve. The final `convergence.png` is written when Matplotlib is present in solver Python. Each new level folder contains the mesh, case, log, history, checkpoint and VTU. If a solve fails or reaches the iteration cap, the series stops and retains previous converged levels.
