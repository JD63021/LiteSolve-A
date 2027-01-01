#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -eu
cd -- "$(dirname -- "$0")"
export ARCH="${ARCH:-sm_86}"
export LITESOLVE_OPEN_P2_RANS=1
unset LITESOLVE_OPEN_PIPE_500D LITESOLVE_OPEN_ENAYET
exec bash launch.sh
