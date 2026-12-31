# Enayet P1+BF3/P0 solver

The native source and Python driver in solver_tree come from the NodalS tetrahedral SST snapshot distributed with EnayetOGrid. Its Apache 2.0 license is in LICENSE. This subset retains the CUDA build dependencies and mesh conversion tools for the monolithic FP64 path. The LiteSolve-A GUI bridge and checkpoint reader are GPL-3.0-or-later.

From the LiteSolve-A root, open the GUI with an existing installation using

```bash
LITESOLVE_BF3_ROOT="$HOME/Downloads/EnayetOGrid/app/bf3p0" bash run_enayet_bf3.sh
```

The variable selects the directory containing the trusted native executable under solver_tree and the matching read_velocity program. Omit the variable for a local build. Neither validation nor the BF3 solve button invokes a compiler.

For a fresh installation, install the CUDA toolkit, a compatible C++17 compiler and GNU Make. Build once from the LiteSolve-A root. Set ARCH for your GPU. The example uses an RTX 3060.

```bash
ARCH=sm_86 JOBS=2 bash app/bf3p0/COMPILE.sh
bash run_enayet_bf3.sh
```

The GUI fills BEND_NODAL_OMEGA_AVG.case with the selected controls in a new run folder. The native solver expects a full tetrahedral domain. Keep the mesh cache, case.json, and matching state and wall snapshots together to reopen a profile. See [the benchmark guide](../../docs/enayet.md).
