#!/bin/bash
# e2e_tables_md.sh RUNS OUTDIR CPU_LOGS: the twelve tables (six scenes, both resolutions) from the runs of tools/e2e_tables.sh (RUNS: its OUTDIR, with
# work_k1..3 and, when BEFORE_EXPORT was given, before_k1..3), medians of three, the order before beside now, the CPU alone from CPU_LOGS (the folder of
# tools/e2e_checks.sh host's logs: a_SCENE.log, a_2_..., a_3_..., a1080_1_...); and the card's memory by stage of each scene (the median run) in
# OUTDIR/memory_SCENE_WxH.txt.
here=$(cd "$(dirname "$0")/.." && pwd)
runs=$1; out=$2; cpu=$3
mkdir -p "$out"
work=$(for d in "$runs"/work_k*; do [ -d "$d" ] && printf "%s," "$d"; done); work=${work%,}
mid=$(ls -d "$runs"/work_k* 2>/dev/null | grep -v "\.txt$" | sed -n 2p)
for s in two_lamps blog_mirror blog_spheres workshop reading_room arcade; do
    for r in 480x270 1920x1080; do
        if [ $r = 480x270 ]; then logs=$cpu/a_$s.log,$cpu/a_2_$s.log,$cpu/a_3_$s.log; else logs=$cpu/a1080_1_$s.log,$cpu/a1080_2_$s.log,$cpu/a1080_3_$s.log; fi
        before=-
        [ -d "$runs/before_k1" ] && before=$runs/before_k1,$runs/before_k2,$runs/before_k3
        python3 "$here/tools/e2e_table.py" $s $r $work $logs $before > "$out/${s}_$r.md" || echo "FAILED $s $r"
        python3 "$here/tools/e2e_memory.py" $mid/${s}_$r > "$out/memory_${s}_$r.txt" 2>&1
    done
done
