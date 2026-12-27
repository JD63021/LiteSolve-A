#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
DEST=${1:-"$HOME/NodalS_UNIFIED_STAGE1"}
if [[ -e "$DEST" ]]; then echo "Refusing to overwrite $DEST; choose a new destination." >&2; exit 2; fi
git clone --single-branch --branch experimental/nodals-lite-generalized-cpu https://github.com/JD63021/NodalS.git "$DEST"
git -C "$DEST" checkout --detach 40ca5a93f2597898e6038654517e6be8386dc75d
git -C "$DEST" switch -c experimental/nodals-unified-stage1
python3 "$HERE/install_overlay.py" "$DEST"
printf '\ncd "%s/turbulence/nodals_lite"\n' "$DEST"
