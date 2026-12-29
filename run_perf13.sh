#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -eu
base="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH="$base/app${PYTHONPATH:+:$PYTHONPATH}"
py="${LITESOLVE_SOLVER_PYTHON:-$HOME/miniconda3/bin/python}"
if [ ! -x "$py" ]; then py=python3; fi
exec "$py" -u -m perf13.runner "$@"
