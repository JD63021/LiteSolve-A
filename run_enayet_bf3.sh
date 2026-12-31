#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export LITESOLVE_ENAYET_BF3=1
unset LITESOLVE_ENAYET_PIPE LITESOLVE_ENAYET_TETS LITESOLVE_ENAYET_MESH
exec bash run_enayet.sh "$@"
