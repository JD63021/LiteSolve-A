#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -eu
cd -- "$(dirname -- "$0")/app"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${LITESOLVE_SOLVER_PYTHON:-python3}" -u -m brp0.example "$@"
