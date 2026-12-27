# Beta validation snapshot

This release reconstructs the M5.2 application and previous numerical solver integrations from the delivered source packages. It excludes workstation projects, generated meshes/solution fields, logs and binary libraries. It does not include unrecorded edits on a workstation.

Release-preparation checks:

- 15 exact source-predecessor SHA-256 comparisons: passed.
- 70 Python GUI/mesh/benchmark/traction/configuration unit tests: passed (headless; Gmsh plugin calls mocked).
- Both resident C++ host algebra tests: passed (true relative saddle-point residuals approximately 3.81e-12 and 5.41e-12).
- Python syntax checks: passed.

Previously reported workstation regressions include 64 straight/rotated laminar runs, the BF3 centroid and DCC steady RANS suites, 42 DCC and flat/curved multiport follow-up runs, and 16 final fast transient runs. The resident CUDA saddle-point test and both eight-step smoke tests passed on the workstation. On the 583,680-tetrahedron pipe the original and integrated native PERF10 runs reported 103.866 and 103.912 ms per production iteration respectively. The recent GUI 50D pipe studies established the benchmark workflow and corrected pipe local-sizing path. These are recorded historical tests, not fresh tests of arbitrary meshes or the combined release installer.

The fresh-install script uses pinned upstream source and replays the original native build gates. Fresh CUDA compilation, live Qt, Gmsh 5 layer generation and a complete fresh install must be verified on the target machine. The adaptive workspace remains separate. Use graded meshes, inspect the actual centroid y+ and assess pressure-gradient sensitivity to mesh refinement.
