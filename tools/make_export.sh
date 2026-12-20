#!/bin/bash
# make_export.sh HOST BUILD [CUDA_ARCH] [TARGET...]: builds the renderer's program. HOST is this repository's host/ folder (the files of the CPU program, BOLT, that the
# renderer changes or adds). BOLT's cpp folder at host/BOLT_COMMIT is taken from BOLT_REPO, host/ is laid over it under BUILD/tree/cpp, and the copy is configured
# with the device stages of src/ (-DBOLT_CUDA_ROOT) and the exporter of export/ (-DBOLT_EXPORT_DIR) and built in BUILD/build.
# Environment: BOLT_REPO (default ../BOLT), NVCC (default /usr/local/cuda-12.9/bin/nvcc; the timing machine /usr/local/cuda-13.0/bin/nvcc with arch 86), OPTIX, JOBS (default 24),
# MAKER (default make; a wrapper around make may be given), EXTRA (more cmake arguments), TREE_ONLY=1 (the copy only, nothing configured or built).
# Run: BOLT_EXPORT_READ="W H [read options]" reads the solved frame in the program itself; BOLT_EXPORT_BCU=FILE writes its container; BOLT_EXPORT_VERIFY=1 checks the container.
# THE ADDRESS SPACE of the program must be allowed at least 250 GB (ulimit -v 250000000).
# Default target: scope_replay_fp32 (binary BUILD/build/scope_replay.fp32). Log: BUILD/make.log; the last line says DONE or FAILED.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
tree=$(cd "$1" && pwd) || exit 1
build=$2
arch=${3:-${ARCH:-70}}
shift 3 2>/dev/null || shift $# 2>/dev/null
targets=${*:-scope_replay_fp32}
nvcc=${NVCC:-/usr/local/cuda-12.9/bin/nvcc}
optix=${OPTIX:?set OPTIX to the OptiX SDK folder}
jobs=${JOBS:-24}
mk=${MAKER:-make}
mkdir -p "$build" || exit 1
build=$(cd "$build" && pwd)
exec > "$build/make.log" 2>&1
# The CPU program: BOLT's cpp folder at the commit in host/BOLT_COMMIT (BOLT_REPO, default the checkout beside this repository), with host/ laid over it
# (the files of the CPU program that this renderer changes or adds). Made again when host/ or the commit changed.
bolt_repo=${BOLT_REPO:-$here/../BOLT}
bolt_commit=$(cat "$here/host/BOLT_COMMIT")
tree_id=$( (echo "$bolt_commit"; cd "$tree" && find . -type f | sort | xargs md5sum) | md5sum | cut -c1-32)
mkdir -p "$build/tree"
# REUSE_COPY=1: the copy already under BUILD/tree (made by an earlier run, here or copied from the machine that made it) is used as it is.
if [ -n "${REUSE_COPY:-}" ] && [ -d "$build/tree/cpp" ]; then
    echo "the copy under $build/tree is used as it is"
elif [ "$tree_id" != "$(cat "$build/tree/.head" 2>/dev/null)" ]; then
    rm -rf "$build/tree/cpp"
    mkdir -p "$build/tree/cpp"
    git -C "$bolt_repo" archive "$bolt_commit" cpp | tar -x -C "$build/tree" || { echo "BOLT at $bolt_commit is not in $bolt_repo"; echo FAILED; exit 1; }
    while read -r gone; do [ -n "$gone" ] && rm -f "$build/tree/cpp/$gone"; done < "$tree/BOLT_EXCLUDE.txt"
    tar -c -C "$tree" --exclude=./BOLT_COMMIT --exclude=./BOLT_EXCLUDE.txt . | tar -x -C "$build/tree/cpp"
    echo "BOLT at $(echo "$bolt_commit" | cut -c1-8) with $(cd "$tree" && find . -type f | wc -l) files of host/ over it"
    echo "$tree_id" > "$build/tree/.head"
fi
cuda_major=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
shim=; [ "${cuda_major:-0}" -lt 13 ] && shim="-DCMAKE_CUDA_FLAGS=--pre-include=$here/tools/solve_cuda12_shim.h"
builder="-DOptiX_INSTALL_DIR=$optix"   # (the exporter has the read in it when the OptiX folder is known)
grep -rq --include=CMakeLists.txt BOLT_WITH_GPU_BUILDER "$build/tree/cpp" && builder="$builder -DBOLT_WITH_GPU_BUILDER=ON"
mkdir -p "$build/tmp" && export TMPDIR="$build/tmp"   # nvcc's intermediate files stay under the build folder, never /tmp
[ -n "${TREE_ONLY:-}" ] && { echo "TREE ONLY: the copy is made, nothing is configured or built"; exit 0; }
cmake -S "$build/tree/cpp" -B "$build/build" -DCMAKE_BUILD_TYPE=Release -DBOLT_RESEARCH_FP64=OFF $builder \
      -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_COMPILER="$nvcc" -DBOLT_EXPORT_DIR="${EXPORT_DIR:-$here/export}" -DBOLT_CUDA_ROOT="$here" \
      -DBOLT_LOAD_TABLES=ON -DBOLT_WITH_CUDA_SOLVE=ON -DBOLT_WITH_CUDA_ASSEMBLY=ON -DBOLT_WITH_CUDA_READ=ON -DBOLT_WITH_CUDA_KEPT=ON \
      -DBOLT_KEPT4_BOUNDS=ON -DBOLT_WITH_CUDA_ANSWER=ON $shim ${EXTRA:-} > /dev/null || { echo FAILED; exit 1; }
$mk -C "$build/build" -j"$jobs" $targets || { echo FAILED; exit 1; }
echo DONE
