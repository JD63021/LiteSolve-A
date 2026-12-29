# LiteSolve-A Windows source preview

The base application is JD63021/LiteSolve-A commit 79492af6aae64a45cb7e186e5627090bb37b6946. The native Windows build and launcher, MPI adaptation, CUDA library exports, Windows process supervision and smoke checks are included as source. This package contains the RANS paths and necessary adapters from the upstream application. Historical references to the complete Linux package below document the source lineage. Only the resident case adapter is needed from its installers.

## Native PERF10 update

The PERF10 solver source comes from JD63021/NodalS at 19353e263bfb1c95a68335bc79fbb52c711146a5. The resident FGMRES adapter, core, native matrix check and audit patches come from JD63021/LiteSolve-A at 79492af6aae64a45cb7e186e5627090bb37b6946. The native Windows adaptation adds the build and runner, DLL exports, CUDA finite checks, host memory reporting, checkpoint publication, GUI dispatch and a scale-aware continuity audit for the tagged smooth pipe. The app uses the resident case policy in installers/resident/resident. The source in app/perf10 is compiled locally. The existing licenses and attributions below apply.

# Source and license provenance

The application combines the recovered LiteSolve desktop interface, Adaptive M1–M6 and Unified M1–M5.2, with the NodalS-lite solver integrations. New application modules carry GPL-3.0-only or GPL-3.0-or-later identifiers; this beta is distributed under GPL version 3. Retain each source file's original notice. The earlier ParaView adapter is MIT-licensed (see LICENSE-PARAVIEW-ADAPTER.txt). The upstream NodalS code is Apache-2.0; see Apache-2.0.txt. This does not relicense upstream repositories or separately installed dependencies.

Pinned source revisions in https://github.com/JD63021/NodalS:

- CPU MPI SIMPLE and distributed AMG under `app/cpu_mpi` derive from `experimental/nodals-lite-cpu-mpi` at `18472d5c1d1fde305023252afb298cd8662b99e2`. This release adds the GUI launcher, named benchmark mesh support, slip and prescribed sidewall handling, pipe residual reference, GUI diagnostics, per-level AMG sweeps and combined absolute and relative pressure stopping criteria. The included channel mesh routine comes from tests/audit_cpu_omp_m1.py.
- Generalized CPU/assembled foundation: `40ca5a93f2597898e6038654517e6be8386dc75d`.
- Native PMIS / fast transient source: `95f7493e09a4b7bae8aa75c5fff62a7e066eb7ee`.
- PERF10 GPU-resident engine: `19353e263bfb1c95a68335bc79fbb52c711146a5`.

The isolated `app/perf13` source comes from the supplied VE_Wide_BF3 package, including the native FP32 SIMPLE, PMIS, BF3 and k–τ SST sources and their upstream headers. The integrated launcher, case adapter, physical scaling, residual checks and checkpoint publication support the LiteSolve-A workspace. The archive excludes compiled CUDA libraries.

The `solver_overlays` directory preserves the source patches and their predecessor checksums. `installers/resident` preserves M4.1, including its CUDA and smoke-test gates. `legacy_adaptive` retains the MultiPort backend used by the separate legacy Adaptive workspace, with its M2 early-accept and M5 control patches. Reused NodalS C++/CUDA source and vendor headers are covered by the upstream notices; the separate DCC and fast transient ports retain their accompanying documentation. The TGV reference data have source attribution in the associated `reference/SOURCE.md`.

Gmsh, PySide6, VTK, ParaView, CUDA and other external dependencies are installed separately, not redistributed as binaries. No claim is made that they are relicensed. Review third-party notices when redistributing modified bundles.
