#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Reuse a working LiteSolve installation without changing its files.
set -eu
cd -- "$(dirname -- "$0")/app"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
if [ -n "${LITESOLVE_GUI_PYTHON:-}" ]; then
    exec "$LITESOLVE_GUI_PYTHON" -m nodals_gui
fi
for interpreter in "$HOME/litesolve-gui-venv/bin/python" "$HOME/miniconda3/bin/python" python3; do
    if "$interpreter" -c 'import PySide6, scipy, matplotlib' >/dev/null 2>&1; then
        exec "$interpreter" -m nodals_gui
    fi
done
echo 'Set LITESOLVE_GUI_PYTHON to the Python executable used for your existing LiteSolve GUI.' >&2
exit 1
