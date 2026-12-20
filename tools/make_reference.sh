#!/bin/bash
# make_reference.sh [BUILD]: the pinned CPU program for the read's checks. BOLT's cpp folder at reference/COMMIT (BOLT_REPO, default the checkout beside this
# repository) is laid in reference/cpp (not committed), reference/export.patch is applied (access to data and intermediate values, never a result), and the
# program is built in single precision in BUILD (default build/reference; JOBS threads, default 24). Log: BUILD/make.log; the last line says DONE or FAILED.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
build=${1:-$here/build/reference}
bolt_repo=${BOLT_REPO:-$here/../BOLT}
mkdir -p "$build" || exit 1
exec > "$build/make.log" 2>&1
rm -rf "$here/reference/cpp"
git -C "$bolt_repo" archive "$(cat "$here/reference/COMMIT")" cpp | tar -x -C "$here/reference" || { echo FAILED; exit 1; }
(cd "$here" && patch -p1 < reference/export.patch) || { echo FAILED; exit 1; }
cmake -S "$here/reference/cpp" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBOLT_RESEARCH_FP64=OFF -DBOLT_WITH_OPTIX=OFF -DBOLT_RASTER_CONSTRUCTION=OFF > /dev/null || { echo FAILED; exit 1; }
make -C "$build" -j"${JOBS:-24}" read_scene_fp32 || { echo FAILED; exit 1; }
echo DONE
