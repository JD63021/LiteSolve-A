#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -eu
base="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH="$base/app${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
for py in "${LITESOLVE_GUI_PYTHON:-}" "$HOME/litesolve-gui-venv/bin/python" "$HOME/miniconda3/bin/python" python3; do
    if [ -n "$py" ] && "$py" -c 'import numpy,scipy' >/dev/null 2>&1; then
        exec "$py" -m nodals_gui.export_mesh_presets "$@"
    fi
done
echo 'Choose the existing GUI Python using LITESOLVE_GUI_PYTHON.' >&2
exit 1
