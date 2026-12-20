#!/bin/bash
# export_direct.sh SCENE... : the CPU's direct light at the camera events of each scene at 480 x 270 (out/fe2/SCENE.dd), one after
# another, under the memory guard. The container the exporter writes on the way is thrown away.
cd "$(dirname "$0")/.." || exit 1
mkdir -p out/fe2 out/logs
for scene in "$@"; do
    OMP_NUM_THREADS=25 bash -c "ulimit -v 25000000; exec build/cuda/export_read $scene out/fe2/dd_$scene.tmp 480 270 \
        --numerics=reference/cpp/configs/numerics_fp32.txt --direct-dump=out/fe2/$scene.dd --no-check" \
        > out/logs/dd_$scene.log 2>&1
    rm -f out/fe2/dd_$scene.tmp
done
