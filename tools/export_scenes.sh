#!/bin/bash
# export_scenes.sh SCENE... : the container, the CPU's Field picture (.fld), the first events (.fe) and the direct term (.dd) of each scene at
# 480 x 270, one after another, under the memory guard; logs in out/logs. Run two of these at a time at most.
cd "$(dirname "$0")/.." || exit 1
mkdir -p out/fe2 out/logs
for scene in "$@"; do
    OMP_NUM_THREADS=25 bash -c "ulimit -v 25000000; exec build/cuda/export_read $scene out/fe2/$scene.bcu 480 270 \
        --numerics=reference/cpp/configs/numerics_fp32.txt --field-dump=out/fe2/$scene.fld --first-events=out/fe2/$scene.fe \
        --direct-dump=out/fe2/$scene.dd --no-check" > out/logs/fe2_$scene.log 2>&1
done
