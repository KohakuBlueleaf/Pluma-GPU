#!/bin/bash
# e2e_once.sh OUTDIR: the lead's one run on the merged tree (built by tools/make_export.sh: E2E_EXPORT, with the read_gpu READ_GPU for the container fallback), 1920 x 1080,
# each scene at its preset of e2e-8 (workshop P9, reading_room P9, arcade P7, two_lamps P9), the order the lead asked for, ONE run a scene on a whole card:
#   1. the frame's check against the host program: the one command's picture against the CPU program's own (HOSTPICS/SCENE/SCENE_lookup_map_a.npy at 1920x1080: made here by
#      read_scene on the CPU when missing, 24 threads, no card) and against the last accepted picture of the command (ACCEPTED/SCENE.npy, the final pictures of e2e-8);
#   2. the stage table: every row of the command folded into the nine boxes of the report's figure, adding up to the wall, the card's start as its own line, what is
#      outside the frame (tools/e2e_boxes.py).
# Result: OUTDIR/once.md (check lines, the nine boxes), the logs of each run under OUTDIR/work/SCENE_1920x1080. Environment: E2E_EXPORT (the build), READ_GPU, E2E_NUMERICS,
# CARDSLOT (a command prefix that gives the card; unset: the card of CARD), HOSTPICS (default build/e2e_cpu1080), ACCEPTED (default build/e2e_pic_p), HOSTBIN (read_scene of the
# build, for the host pictures when missing). The command's switches are those of tools/render_e2e.sh (the hand post, the early entry, the pool 2,560 MB, the lamp stage on the card).
here=$(cd "$(dirname "$0")/.." && pwd)
out=$1; mkdir -p "$out/work"
hostpics=${HOSTPICS:-$here/build/e2e_cpu1080}; accepted=${ACCEPTED:-$here/build/e2e_pic_p}
# the previous accepted picture's PSNR to the host (e2e-8: the one command at its preset against the CPU program)
declare -A prev_psnr=([workshop]=30.13 [reading_room]=28.05 [arcade]=25.21 [two_lamps]=45.41)
declare -A preset=([workshop]=P9 [reading_room]=P9 [arcade]=P7 [two_lamps]=P9)
: > "$out/once.md"; echo "# the one run: 1920 x 1080, one run a scene, each scene at its preset" >> "$out/once.md"
boxes=()
verdict=0
for s in workshop reading_room arcade two_lamps; do
    nc=0; [ "$s" = reading_room ] && nc=1
    if [ ! -f "$hostpics/$s/${s}_lookup_map_a.npy" ]; then
        mkdir -p "$hostpics/$s"
        ( ulimit -v 60000000; . "$here/tools/solve_env.sh"; solve_env_off; OMP_NUM_THREADS=24 "${HOSTBIN:?HOSTBIN: read_scene.fp32 of the build, for the host pictures}" "$s" 1920 1080 out="$hostpics/$s" tag=a > "$hostpics/$s.log" 2>&1 )
    fi
    GUARD=${GUARD:-260000000} E2E_PRESET=${preset[$s]} E2E_NOCOLOUR=$nc BOLT_LAMP_DEVICE=1 E2E_WORK="$out/work" "$here/tools/render_e2e.sh" "$s" 1920 1080 "$out/${s}.png" > "$out/work/$s.txt" 2>&1
    w=$out/work/${s}_1920x1080
    args=("$s" "$w/picture_read.npy" "$hostpics/$s/${s}_lookup_map_a.npy")
    [ -f "$accepted/$s.npy" ] && args+=("$accepted/$s.npy" "${prev_psnr[$s]}")
    python3 "$here/tools/e2e_check_npy.py" "${args[@]}" >> "$out/once.md" 2>&1 || verdict=1
    boxes+=("$s=$w")
    rm -f "$w/frame.bcu"
done
echo "" >> "$out/once.md"
echo "the frame's check: $([ $verdict = 0 ] && echo 'all four PASS' || echo 'a line says LOOK HERE')" >> "$out/once.md"
echo "" >> "$out/once.md"
python3 "$here/tools/e2e_boxes.py" "${boxes[@]}" >> "$out/once.md"
cat "$out/once.md"
