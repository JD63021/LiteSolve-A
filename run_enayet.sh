#!/usr/bin/env bash
set -eu
if [[ "${1:-}" == "--tets" ]]; then
  [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo 'Expected --tets COUNT'; exit 2; }
  unset LITESOLVE_ENAYET_MESH
  export LITESOLVE_ENAYET_TETS="$2"
elif [[ -n "${1:-}" ]]; then
  export LITESOLVE_ENAYET_MESH="$(realpath -- "$1")"
fi
cd -- "$(dirname -- "$0")"
export LITESOLVE_OPEN_ENAYET=1
unset LITESOLVE_OPEN_PIPE_500D
export LITESOLVE_SOLVER_PYTHON="${LITESOLVE_SOLVER_PYTHON:-$(command -v python3)}"
if [[ -z "${LITESOLVE_MESH_PYTHON:-}" ]];then
 for py in "$HOME/litesolve-gui-venv/bin/python" "$HOME/miniconda3/bin/python" "$(command -v python3)" "$HOME/gmsh5-venv/bin/python";do
   if [[ -x "$py" ]] && "$py" -c 'import gmsh,numpy,scipy;assert gmsh.__version__.startswith("5.") and hasattr(gmsh.plugin,"setNumbers")' >/dev/null 2>&1;then export LITESOLVE_MESH_PYTHON="$py";break;fi
 done
fi
exec bash launch.sh
