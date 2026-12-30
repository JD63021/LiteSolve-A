#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for test in enayet_metric enayet_pd;do
 "${CXX:-g++}" -std=c++17 -O0 -ffunction-sections -fdata-sections -Wl,--gc-sections -Iapp/enayet_engine/perf10/src -DNODALS_BF3_LR -DNODALS_BF3_STAB -DNODALS_BF3_FULL32 -DNODALS_SCALAR_DIRECT -DNODALS_WALL_SPLIT "tests/$test.cpp" -o "$tmp/$test"
 "$tmp/$test"
done
