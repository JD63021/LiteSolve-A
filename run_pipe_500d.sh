#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -eu
base="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ "${1:-}" == "--gui" ]]; then
    export LITESOLVE_OPEN_PIPE_500D=1
    exec bash "$base/launch.sh"
fi
export PYTHONPATH="$base/app${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${LITESOLVE_SOLVER_PYTHON:-$HOME/miniconda3/bin/python}"
if [[ ! -x "$py" ]]; then py=python3; fi
exec "$py" -u -m nodals_gui.run_pipe_500d "$@"
