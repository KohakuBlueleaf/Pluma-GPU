#!/bin/bash
# run_read_scene.sh BINARY OUTDIR TAG SCENE [THREADS]: one read_scene run at 480 x 270 with the defaults, under the
# memory guard; the log goes to out/logs/TAG_SCENE.log.
bin=$1; out=$2; tag=$3; scene=$4; threads=${5:-30}
mkdir -p "$out" out/logs
OMP_NUM_THREADS=$threads bash -c "ulimit -v 25000000; exec $bin $scene 480 270 out=$out tag=$tag" > out/logs/${tag}_${scene}.log 2>&1
echo "$scene $tag exit $?"
