#!/bin/bash
# make_references.sh SCENE... : the CPU's pictures of each scene at 480 x 270 in out/ref (the pinned program, 25 threads, memory guard):
# flight (g, reps) (1,1) (2,1) (2,4), ray (1,1) (2,1), field. One after another; run two of these at a time at most.
cd "$(dirname "$0")/.." || exit 1
mkdir -p out/ref out/logs
for scene in "$@"; do
    for config in "flight 1 1" "flight 2 1" "flight 2 4" "ray 1 1" "ray 2 1" "field 1 1"; do
        set -- $config
        reader=$1; g=$2; reps=$3
        tag=${reader}_g${g}_r${reps}
        OMP_NUM_THREADS=25 bash -c "ulimit -v 25000000; exec build/reference/read_scene.fp32 $scene 480 270 out=out/ref tag=$tag reader=$reader g=$g reps=$reps" \
            > out/logs/ref_${tag}_$scene.log 2>&1
    done
done
