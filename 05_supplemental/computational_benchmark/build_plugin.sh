#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$source_dir/../.." && pwd)"
destination="$root/minimal_reproduction/outputs/computational_benchmark"
prefix="${LAMMPS_PREFIX:?Set LAMMPS_PREFIX to the matching LAMMPS shared-library installation}"
headers="${LAMMPS_HEADERS:?Set LAMMPS_HEADERS to the matching LAMMPS source headers}"
mkdir -p "$destination/plugin"
"${CXX:-mpicxx}" -std=c++17 -O3 -DNDEBUG -DLAMMPS_SMALLBIG -DMPICH_SKIP_MPICXX -fPIC -shared \
    -I "$headers" -I "$prefix/include" -I "$source_dir/forcefield" \
    "$source_dir/forcefield/pair_zipoli_curioni.cpp" "$source_dir/zipoli_plugin.cpp" \
    -L "$prefix/lib" -Wl,-rpath,"$prefix/lib" -Wl,-z,defs -llammps \
    -o "$destination/plugin/zipolicurioniplugin.so"
