# NodalS M4.3 | 128³ Taylor–Green vortex at Re = 1600

Keep the earlier NodalS_TGV_M4, NodalS_TGV_M4_1 and NodalS_TGV_M4_2 directories alongside this directory for automatic comparison. Earlier results are read only. The mesh has 2,097,152 periodic nodes, 8,388,608 scalar unknowns and 12,582,912 tetrahedra. The P1/P1 equations, stabilization, time step and convergence tolerances match tgv64.case.

## Run on GPU 1

Use the existing Python environment with NumPy, SciPy and Matplotlib. The CUDA library builds on first use.

```bash
cd "$HOME/Downloads/NodalS_TGV_M4_3"
export NVCC=/usr/local/cuda-12.2/bin/nvcc CUDA_ARCH=sm_86
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$HOME/miniconda3/bin/python"
"$PY" -u run.py tgv128.case
```

FGMRES restarts every 12 iterations with a cap of 180 per Picard correction. The shared AMG interpolation has at most two entries per row. Point Jacobi uses two pre-sweeps and two post-sweeps. The SIMPLE-only pcg setting is inactive. BDF1 starts the run and BDF2 takes over at step 2. Both Picard and FGMRES relative tolerances are 0.001. A step fails if 25 corrections cannot reach the Picard tolerance.

Host setup builds the mesh, writes the initial frame and constructs the AMG hierarchy before GPU allocation. The console reports solver buffers and device memory after allocation and step 2. The first two steps print individual Picard corrections. Check the accepted step rel column and the FG count, which sums iterations over all corrections. To see every correction throughout the run, append --verbose.

The monitor starts automatically. Reopen with `"$PY" monitor.py` from this directory. Use `--no-monitor` to run without the GUI. Open the printed tgv.pvd in ParaView and reload to see the growing series. Every PVD snapshot includes all saved frames from the initial condition. Accepted steps are recorded in history.csv even between frame writes.

| Case | Periodic nodes | Tetrahedra | VTU interval | Frames | Approximate disk use |
|---|---:|---:|---:|---:|---:|
| tgv16.case | 4,096 | 24,576 | 10 | 201 | 339 MB |
| tgv32.case | 32,768 | 196,608 | 10 | 201 | 2.66 GB |
| tgv64.case | 262,144 | 1,572,864 | 50 | 41 | 4.31 GB |
| tgv128.case | 2,097,152 | 12,582,912 | 50 | 41 | 34.31 GB (31.95 GiB) |
| tgv32_shift.case | 32,768 | 196,608 | 100 | 21 | 278 MB |

The 128³ case advances 2,000 steps of 0.01 to time 20. There is a frame at step zero and every 50 accepted steps. The cumulative index refreshes every two new frames and at completion. To save less data, append `--vtu-every 100 --pvd-every 1` for 21 frames and about 16.4 GiB.

## Read the result

The solver generates comparisons at completion. Run `"$PY" compare_dns.py --show` again at any time. The script chooses the latest completed baseline per resolution at Re = 1600 through time 20, prints the selected directories and warns if numerical controls differ. Pass explicit result directories after the script name to select older histories. The included [reference notes](reference/SOURCE.md) describe the DNS data and attribution.

- comparison/tgv_dns.png plots kinetic energy, fraction remaining, total energy loss rate and enstrophy. Each curve uses its own initial energy.
- comparison/energy_budget.png splits total loss rate into molecular and residual contributions. The residual includes discretization, stabilization, time integration and solver effects. It cannot by itself identify a single mechanism.
- comparison/metrics.csv records peak values and times, errors at the DNS dissipation peak, whole-curve relative L2 errors and interval losses. comparison/curves.csv contains the aligned time series. comparison/runs.json records the input paths and settings.

Kinetic energy is the volume average of half the squared velocity magnitude, integrated with the consistent P1 mass. Enstrophy is the volume average of half the squared vorticity magnitude. The comparison computes the negative derivative of kinetic energy from every accepted step using a centered difference, with second-order one-sided differences at the ends. Its peak search starts at time 1 to exclude the initial adjustment. Only the computed loss-rate plots omit times below 0.1.

The early loss is each run's initial kinetic energy minus its energy at the DNS dissipation peak, time 8.98. Late loss is the decrease from 8.98 to 20. Each error divides the difference in loss by the corresponding DNS loss. Inspect both signs because errors can cancel over the full run. Check whether the early excess shrinks with refinement, the loss-rate peak moves toward 8.98 and the enstrophy curve approaches DNS.

## Optional test of the tetrahedral split

Run this after the original 32³ solution is available. Reuse the environment above.

```bash
"$PY" -u run.py tgv32_shift.case
"$PY" compare_dns.py --split --show
```

The second pattern shifts the alternating reflections by one cube along x. Each cube's body diagonal changes. The nodes, analytic nodal initial fields, periodic boundary conditions, element sizes, time step and solver settings are the same. Compare the two curves and the printed changes in peak time, height, early loss and final energy. A change comparable to the discrepancy from DNS would warrant investigating mesh alignment. Agreement tests this specific change only. It does not establish independence from arbitrary tetrahedral meshes or element order.

The shifted result is labeled 32x in the terminal, gets a separate comparison_split directory and never replaces the standard 32³ series in the refinement comparison. If the baseline is missing, run the original tgv32.case or point the comparator at both completed results explicitly.
