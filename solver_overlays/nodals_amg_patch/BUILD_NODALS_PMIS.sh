#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run in turbulence/nodals_lite. Source from the pinned original NodalS repo.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
rev=95f7493e09a4b7bae8aa75c5fff62a7e066eb7ee
repo=${NODALS_REPO:-$(git rev-parse --show-toplevel)}
if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
  git -C "$repo" fetch --no-tags origin "$rev"
fi
mkdir -p vendor build
stage=$(mktemp -d "$PWD/vendor/.pmis_source.XXXXXX")
trap 'rm -rf "$stage"' EXIT
git -C "$repo" archive "$rev" transient/tgv/vendor/nodals_amg | tar -xf - -C "$stage"
source="$stage/transient/tgv/vendor/nodals_amg"
for f in foam_mesh_g2.hpp g2_host.hpp g3_host.hpp g4_host.hpp g5_sa_host.hpp g8_cf_hierarchy_host.hpp; do test -s "$source/$f"; done
# The imported upstream headers are unmodified. They contain the actual original
# multicore PMIS splitting, ext+i interpolation and native PtAP implementation.
"${CXX:-g++}" -O3 -std=c++17 -shared -fPIC -pthread -I"$source" unified/nodals_pmis.cpp -o "$stage/libnodals_pmis_host.so"
mkdir -p vendor/nodals_pmis_pinned
cp "$source/"*.hpp vendor/nodals_pmis_pinned/
printf '%s\n' "$rev" > vendor/nodals_pmis_pinned/UPSTREAM_COMMIT
mv "$stage/libnodals_pmis_host.so" build/libnodals_pmis_host.so
