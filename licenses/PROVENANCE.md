# Source and license provenance

The application combines the recovered LiteSolve desktop interface, Adaptive M1–M6 and Unified M1–M5.2, with the NodalS-lite solver integrations. New application modules carry GPL-3.0-only or GPL-3.0-or-later identifiers; this beta is distributed under GPL version 3. Retain each source file's original notice. The earlier ParaView adapter is MIT-licensed (see LICENSE-PARAVIEW-ADAPTER.txt). The upstream NodalS code is Apache-2.0; see Apache-2.0.txt. This does not relicense upstream repositories or separately installed dependencies.

Pinned source revisions in https://github.com/JD63021/NodalS:

- Generalized CPU/assembled foundation: `40ca5a93f2597898e6038654517e6be8386dc75d`.
- Native PMIS / fast transient source: `95f7493e09a4b7bae8aa75c5fff62a7e066eb7ee`.
- PERF10 GPU-resident engine: `19353e263bfb1c95a68335bc79fbb52c711146a5`.

The `solver_overlays` directory preserves the source patches and their predecessor checksums. `installers/resident` preserves M4.1, including its CUDA and smoke-test gates. `legacy_adaptive` retains the MultiPort backend used by the separate legacy Adaptive workspace, with its M2 early-accept and M5 control patches. Reused NodalS C++/CUDA source and vendor headers are covered by the upstream notices; the separate DCC and fast transient ports retain their accompanying documentation. The TGV reference data have source attribution in the associated `reference/SOURCE.md`.

Gmsh, PySide6, VTK, ParaView, CUDA and other external dependencies are installed separately, not redistributed as binaries. No claim is made that they are relicensed. Review third-party notices when redistributing modified bundles.
