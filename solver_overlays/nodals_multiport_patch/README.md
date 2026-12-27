# NodalS-lite multiport and DCC static divergence fix

This is an additive patch for the installed DCC centroid overlay, not a new CFD solver. The existing named patch adapter, pressure traction loads, SST equations, transient assembly, and PMIS/FGMRES machinery are reused. No native library is rebuilt. Adaptive RANS and slip walls remain outside this validation scope.

The previous DCC `Assembly.flow` returned a new divergence CSR object at every assembly. Original SIMPLE's P1 cache requires object identity. The fix retains the first geometric divergence matrix B and checks all subsequent CSR graphs and numerical entries against it (relative tolerance 1e-12). A real discrepancy raises an error. It does not cache the changing momentum, PSPG, or pressure-gradient blocks. `static_B_hits` and `static_B_max_rel` are reported at completion.

DCC open-face normal traces are checked independently of the wall traces. The physical velocity is affine in a tetrahedron, and the DCC wall transform must leave the normal trace on all nonwall faces unchanged. That property makes the prescribed port fluxes and PCD Robin integrals consistent. A curved inlet's nodal normals and DCC tangential traces at rim vertices are not a pointwise-exact vector plug; the integrated inward flux is the specified quantity.

## Installation

```
CUDA_VISIBLE_DEVICES=1 bash apply.sh "$HOME/NodalS_UNIFIED_STAGE1/turbulence/nodals_lite"
```

A CPU-only check can be selected with an additional `cpu` argument. The installer checks expected source hashes, runs small native CPU and (by default) GPU multiport algebraic tests using the already built libraries, then backs up and installs the Python files.

## Retest the segregated DCC failure

```
python3 -u retest_dcc.py --backend both --threads 16 --gpu 1 --smoother l1jacobi --segregated-only
```

## Multiport regressions

The original two-inlet three-branch manifold is generated directly (1620 tetrahedra, 532 nodes, refine=1). Header 120 x 30 x 30 mm, outlets 20 x 30 mm, 90 mm channel extensions, six independent wall patch groups. Left/right inlet speeds differ, and three outlet traction pressures differ. Default laminar speeds 0.1/0.08 m/s, viscosity 1.5e-4 m2/s; RANS 3/2.4 m/s, viscosity 1.5e-5 m2/s. Density 1 kg/m3. Steady laminar, BDF2 laminar and steady centroid BF3/DCC use identical connectivity. No exact analytical manifold solution is claimed.

```
python3 -u retest_multiport.py --suite laminar --backend both --threads 16 --gpu 1
python3 -u retest_multiport.py --suite rans --backend both --threads 16 --gpu 1
```

The laminar suite has 10 runs (six steady, four transient); RANS has 12 (six BF3, six DCC). Results, logs, generated meshes and editable cases are kept in a unique `results_unified/multiport_*` directory. `summary.csv` and `summary.json` distinguish convergence from preliminary acceptance gates (flux imbalance <=0.1%, per-inlet normalized flux error <=1e-6%, physical DCC or integrated BF3 wall-normal defect, positive net outlet flows, named steady wall reports, matched solver fields). Outlet pressure targets are natural traction, not prescribed static nodal pressure. Reverse flow is reported, not suppressed. BDF2 uses dt=0.2 s, t=2 s; only accepted time levels are counted.

Optional `--coupled-only`, `--steady-only`, `--wall-normal dcc`, `--refine 2`, `--rotate`, `--geometry curved` or `--geometry curved-grouped` (both disconnected opposed inlets have one shared name/speed), `--prepare-only`. Run flat first. Curved/grouped production nonlinear runs remain verification gates.

## Arbitrary tagged geometry

Create or edit a JSON .case template whose `boundaries` keys exactly match Gmsh physical surface names. Then run (meshio required for Gmsh):

```
python3 prepare_named_case.py --mesh geometry.msh --case template.case --output cases_unified/custom.case --scale 0.001
```

Use scale 1 for metre coordinates; 0.001 only for mm. One connected tetrahedral fluid domain, non-overlapping exterior face partition, physical stationary walls, at least one velocity inlet and one pressure outlet. Inlet speeds use `speed_m_s`, optionally `normalize_flux: true`, or a Cartesian velocity vector; RANS specifies independent `k` and `omega` per inlet. Launch with `run_unified.py` as usual. This utility uses the existing named-mesh adapter; arbitrary new CAD meshing and additional physics remain later work.

## Local verification

Independent native OpenMP frozen DCC tests passed flat, curved, and curved-grouped cases, including 72 cells touching multiple wall faces. Static divergence reuse passed. Full pressure-shift solution relative errors 2.8e-13 to 3.2e-13. Wall-normal velocity <=1.2e-16, open-face normal trace difference <=1e-16. PCD Robin integral matches prescribed inlet flux. Native momentum and SST assembly were used; frozen solutions were checked with SciPy sparse direct solves.

On flat manifold, a separate reference with native DCC assembly, PMIS FGMRES, exact archived wall-distance calculation and sparse-direct turbulence scalar solves reached nonlinear tolerance in 37 iterations for both coupled SIMPLE and PCD/SIMPLE. This is not a full production runner/BiCGStab test. CUDA, segregated SIMPLE and the complete multiport production suites require workstation runs. The installer exercises the frozen native components before editing. No claims of full local production convergence or mesh independence.
