# NodalS MultiPort M1

Standalone solver-side experiment, not a replacement for the installed LiteSolve GUI.
CPU native DCC kernels from Pipe50_CPU_DCC; CUDA kernels from VE_Wide_Mirror_DCC.
CPU uses invariant Bazilevs metric by default; CUDA uses archived legacy metric and resident FP32. Both use centroid Spalding and k-tau SST. No native kernel changes. CUDA adapter has passed host-side geometry/configuration checks only; no CUDA hardware/compiler in the validation environment. CPU tests used sparse LU pressure preconditioning fallback (PyAMG not installed), not the normal PyAMG path. No performance comparison or mesh-independent accuracy claim.

## Run
Requires Python 3, NumPy, SciPy, g++ (C++17/OpenMP), make. PyAMG optional/recommended for CPU. CUDA additionally requires nvcc, NVIDIA driver and nvidia-smi. Install Python deps in an existing conda/venv: `python -m pip install numpy scipy pyamg`.

```
python run.py manifold.case --out results/flat
python run.py manifold_asymmetric.case --out results/asym
python run.py manifold.case --curved --group --out results/curved_group
python run.py manifold.case --refine 2 --steps 2000 --out results/refine2
python run.py manifold_asymmetric.case --backend gpu --check
python run.py manifold_asymmetric.case --backend gpu --gpu 0 --steps 500 --out results/gpu_asym
```

Output directory must not already exist. Open `results/flat/flow.pvd` in ParaView. Each CPU run saves VTUs every `vtu_every` and the final checkpoint, JSON report and history.jsonl. GPU writes its archived checkpoint/history format and PVD. GPU runtime unverified; do not accept output until native audits, inlet checks and residuals are checked. `examples/` contains actual CPU runs (including nonconverged fine case). Command-line overrides do not rewrite the input case. `--check` runs geometry and prescribed inlet flux audits without native assembly.

## Boundary contract
`boundary_conditions.prepare(X,E,patch_faces,bc)` builds all arrays for both backends. X is N x 3 coordinates in metres, E is M x 4 zero-based tetra connectivity, patch_faces maps arbitrary names to exterior triangular connectivity. To import a mesh without the generator use `--mesh mesh.npz`; NPZ arrays are `X`, `E`, `patch__<name>` for each named patch. Set identical names in the JSON case. No Gmsh/CAD importer or GUI changes are included. Every exterior face needs exactly one label. This milestone expects a single connected fluid region, at least one wall/inlet/outlet, no shared inlet-outlet nodes. Conflicting inlet values on common vertices are rejected.

`plug_normal`: speed (m/s), intensity (fraction), length_scale (m). Owner-oriented outward face normals; separately process edge-connected components. Area-weight vertex normals and scale per component to enforce Q=-speed*area. Curved continuous P1 traces cannot be exactly normal to every incident planar triangle at a shared vertex. The face normal mismatch is reported, not hidden. `pressure_outlet`: pressure=0 only, the existing natural zero-traction outlet (not strong nodal p=0). Nonzero pressure, explicit turbulence backflow treatment, other BC types and GUI/CAD import are subsequent work. `wall`: DCC impermeability + Spalding. Flux diagnostics integrate the physical DCC trace rather than raw nodal velocity. Pressure is kinematic (m2/s2).

## Validation
500 steps on 1620 tets: equal, unequal, and curved/disconnected cases. Flux imbalance below 1e-7 percent; relative momentum residuals 1.845e-5, 8.845e-6 and 3.740e-5 respectively. 12960-tet case at 500 steps: momentum 0.03024, continuity 0.0008704, flux error -3.412e-5 percent; not converged. The coarse equal-inlet case is not exactly mirror symmetric because the mesh triangulation is not reflection symmetric. The curved inlet's maximum normal speed error is 0.0382 m/s for 10 m/s prescribed speed. The area-integrated inlet flux is exact to roundoff. Numerical residuals are normalized to first reported post-update residuals in CPU implementation. CUDA uses its original residual convention. The CPU wall-normal correction is verified to roundoff in these cases.
