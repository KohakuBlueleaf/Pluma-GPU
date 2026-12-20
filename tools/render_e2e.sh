#!/bin/bash
# render_e2e.sh SCENE WIDTH HEIGHT OUT.png [keys]: the end-to-end offline render: a scene in, a picture out, every stage that can be on the card on it.
# One process runs the front end on the device (kind=formula front=device formula=device, the keys after OUT.png are added or replace them) and the
# solve on the device (the switches of tools/solve_env.sh, "final"; E2E_NOCOLOUR=1: the final configuration without the colour loop and the packed
# rounds, which reading_room needs): the program scope_replay (host/ over BOLT with the stages of src/), the flow the device solve was accepted in.
# With the exporter built in it (E2E_EXPORT: the folder tools/make_export.sh built; its build/scope_replay.fp32) that process writes the frame's
# container, and this repository's read (READ_GPU CONTAINER WIDTH HEIGHT --reader=flight --preset=lowest --npy=FILE) makes the picture on the card:
# one hold of the card for both, the read started as soon as the container is complete (beside the first process's teardown, which is the driver's:
# the process ends by _Exit, the card is freed after it) and left as soon as its picture's file is closed and its size checked. E2E_NORMAL_EXIT=1: the
# two processes one after the other, each left by its own exit. Without the exporter the program's own host read makes the picture and the output says so.
# BOLT_LAMP_DEVICE=1 in the environment takes the read's maps to the card (the lamp worker's stage; it needs an address-space guard above 200 GB).
# It ends with ONE table: every stage in order, its wall time and "device" or "host", the rows laid end to end against the command's wall
# (tools/e2e_stages.py).
# Environment: E2E_BUILD (default build/e2e: scope_replay.fp32 without the exporter), E2E_EXPORT (default build/export_e2e), READ_GPU (default
# build/cuda/read_gpu), E2E_NUMERICS (the numerics file the container keeps), E2E_WORK (default build/e2e_render), CARDSLOT (a prefix command: the
# card; unset: the card of CARD, default 0), THREADS (24), GUARD (address space in kB, default 160000000).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
if [ $# -lt 4 ]; then sed -n 2,20p "$0" | sed 's/^# \{0,1\}//'; exit 2; fi
scene=$1; width=$2; height=$3; png=$4; shift 4
lamp=${BOLT_LAMP_DEVICE:-}
export_dir=${E2E_EXPORT:-$here/build/export_e2e}
read_gpu=${READ_GPU:-$here/build/cuda/read_gpu}
numerics=${E2E_NUMERICS:-$here/reference/cpp/configs/numerics_fp32.txt}
work=${E2E_WORK:-$here/build/e2e_render}/${scene}_${width}x${height}
threads=${THREADS:-24}
guard=${GUARD:-160000000}
mkdir -p "$work" || exit 1
rm -f "$work"/*
. "$here/tools/solve_env.sh"
solve_env_off
if [ "${E2E_NOCOLOUR:-0}" = 1 ]; then solve_env_nocolour; else solve_env_final; fi
[ -n "$lamp" ] && export BOLT_LAMP_DEVICE=$lamp
# the hand worker's post of the solve's results (BOLT_HAND_POST) with the operators' wire off (on, the H of the card holds 13-bit weights and the post's products
# differ from the host's by 1e-3; off they are equal to rounding): E2E_HAND=0 leaves both as the solve's final configuration has them
# the solve's early entry of the scene's tables (what of them depends on the cells alone, on a thread of its own beside the stages that follow): E2E_PREPARE_EARLY=0 leaves it
[ "${E2E_PREPARE_EARLY:-1}" = 1 ] && export BOLT_PREPARE_EARLY=1
if [ "${E2E_HAND:-1}" = 1 ]; then export BOLT_HAND_POST=1 BOLT_OPERATOR_WIRE=0; fi
# E2E_EXTRA: more "NAME=value" words exported for the run (a measuring knob of one stage, for example BOLT_SCOPE_BUDGET_MB)
for w in ${E2E_EXTRA:-}; do export "$w"; done
# the solve's start-up on a thread of its own beside the front end (BOLT_PREPARE: modules, constants) and, for the lamp end and the read's maps, the second
# earlier device path's own switches of those stages (BOLT_GPU_READ2: the raster of the maps and the lamp's pencil map on the card; BOLT_READ2_PILOT, _DEPOSIT,
# _FOOTPRINT: the pilots' reuse, the lamp's deposits into S on the card, the footprints: the switches the fast preset sets for them; not the switches that replace what
# the device front end does: assembly, load, the fast preset)
[ "${E2E_PREPARE:-1}" = 1 ] && export BOLT_PREPARE=1
# E2E_FRAMES=N: the process renders the frame N times, the camera turned E2E_TURN_DEG (default 3) degrees each time (tools/e2e_frames.py cuts the log)
[ "${E2E_FRAMES:-1}" -gt 1 ] && export BOLT_E2E_FRAMES=$E2E_FRAMES
# the kept relation's pool of the solve is bounded by BOLT_SCOPE_BUDGET_MB (default 3072): 2560 keeps the scope's memory under this project's 8 GB in the largest scene
# (reading_room: 8,450 MiB at 3072, 7,938 at 2560) and moves no scene whose need is smaller
export BOLT_SCOPE_BUDGET_MB=${E2E_BUDGET_MB:-2560}
[ "${E2E_READ2:-1}" = 1 ] && export BOLT_GPU_READ2=1 BOLT_READ2_PILOT=1 BOLT_READ2_DEPOSIT=1 BOLT_READ2_FOOTPRINT=1
if [ -n "${CARDSLOT:-}" ]; then unset CUDA_VISIBLE_DEVICES; prefix=$CARDSLOT; else export CUDA_VISIBLE_DEVICES=${CARD:-0}; prefix=; fi
export OMP_NUM_THREADS=$threads
keys="kind=formula front=device formula=device $*"
now() { date +%s.%N; }
if [ -x "$export_dir/build/scope_replay.fp32" ]; then
    prog=$export_dir/build/scope_replay.fp32; exporting=1
    export BOLT_EXPORT_BCU=$work/frame.bcu BOLT_EXPORT_NUMERICS=$numerics
    # the read in the program that made the frame, from the sections in memory when the card has the room (else the container is written and read_gpu runs on it)
    # the PNG made on the card by the read (read_gpu --png=FILE: the 8-bit rows, the stored blocks and the two checksums by kernels) when this build's read has it; else tools/e2e_png.py
    card_png=""; [ "${E2E_CARD_PNG:-1}" = 1 ] && grep -q -a -e '--png=' "$prog" && card_png=" --png=$work/picture.png"
    [ "${E2E_MEMORY_READ:-1}" = 1 ] && export BOLT_EXPORT_READ="$width $height --reader=flight --preset=${E2E_PRESET:-lowest} --device=0 --npy=$work/picture_read.npy$card_png"
else
    prog=${E2E_BUILD:-$here/build/e2e}/scope_replay.fp32; exporting=0
fi
# what runs while the card is held: the first process, then (exporting) the read
cat > "$work/hold.sh" <<HOLD
#!/bin/bash
ulimit -v $guard
first() { echo LAUNCH_CLOCK \$(date +%s.%N); exec $prog $scene $width $height standard 1 $work $keys; }
second() { echo LAUNCH_CLOCK \$(date +%s.%N); exec $read_gpu $work/frame.bcu $width $height --reader=flight --preset=${E2E_PRESET:-lowest} --device=0 --npy=$work/picture_read.npy$card_png; }
need=\$(( $width * $height * 12 ))
(first) > $work/frame.log 2>&1 &
pid1=\$!
# the card's memory in use, sampled every 50 ms while this runs (tools/e2e_memory.py reads it)
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 50 -i \${CUDA_VISIBLE_DEVICES:-0} > $work/mem_samples.csv 2>/dev/null &
smi=\$!
trap 'kill \$smi 2>/dev/null' EXIT
if [ $exporting = 1 ] && [ -n "\${BOLT_EXPORT_READ:-}" ]; then
    # the read is in the first process (READ_PATH memory) or it wrote the container (READ_PATH file: the read below, beside its teardown)
    until grep -q '^READ_PATH' $work/frame.log 2>/dev/null || ! kill -0 \$pid1 2>/dev/null; do sleep 0.02; done
    if grep -q '^READ_PATH memory' $work/frame.log; then
        until grep -q '^loading laps' $work/frame.log 2>/dev/null || ! kill -0 \$pid1 2>/dev/null; do sleep 0.02; done
        # the picture is closed before the loading line: its size checked, and the command goes on; the process ends by its own _Exit, its teardown is the kernel's
        if [ "\$(stat -c %s $work/picture_read.npy 2>/dev/null || echo 0)" -ge "\$need" ]; then echo 0 > $work/first_status; else echo 1 > $work/first_status; fi
        echo \$(date +%s.%N) > $work/read_done; cp $work/read_done $work/first_end
        exit 0
    fi
fi
if [ $exporting = 1 ] && [ "${E2E_NORMAL_EXIT:-0}" != 1 ]; then
    until grep -q '^EXPORT_AT' $work/frame.log 2>/dev/null || ! kill -0 \$pid1 2>/dev/null; do sleep 0.02; done
    # E2E_CHECK_EXIT=1: the container's md5 at the moment the first process says it is complete (compared with its md5 at the end)
    [ "${E2E_CHECK_EXIT:-0}" = 1 ] && md5sum $work/frame.bcu > $work/bcu_at_ready.md5
    # what the first process holds as it ends (its teardown is the kernel's: the pages and the card's memory it frees)
    grep -h '^VmSize\|^VmRSS\|^VmPin' /proc/\$pid1/status > $work/first_vm.txt 2>/dev/null
    (second) > $work/read.log 2>&1 &
    pid2=\$!
    until grep -q '^loading laps' $work/read.log 2>/dev/null || ! kill -0 \$pid2 2>/dev/null; do sleep 0.02; done
    # the picture's file is closed before read_gpu prints its wall and loading lines: check its size, then leave without its exit
    if grep -q '^loading laps' $work/read.log && [ "\$(stat -c %s $work/picture_read.npy 2>/dev/null || echo 0)" -ge "\$need" ]; then
        echo \$(date +%s.%N) > $work/read_done; kill -9 \$pid2 2>/dev/null
        [ "${E2E_CHECK_EXIT:-0}" = 1 ] && md5sum $work/picture_read.npy > $work/npy_at_kill.md5
    fi
    wait \$pid2 2>/dev/null
    wait \$pid1; echo \$? > $work/first_status; echo \$(date +%s.%N) > $work/first_end
    if [ ! -s $work/read_done ]; then
        # the read did not finish beside the teardown (the card was not yet free): once more, alone
        (second) > $work/read.log 2>&1
        echo \$(date +%s.%N) > $work/read_done
    fi
else
    wait \$pid1; echo \$? > $work/first_status; echo \$(date +%s.%N) > $work/first_end
    if [ $exporting = 1 ]; then
        (second) > $work/read.log 2>&1
        echo \$(date +%s.%N) > $work/read_done
    fi
fi
HOLD
t0=$(now)
$prefix bash "$work/hold.sh"
t1=$(cat "$work/first_end" 2>/dev/null)
[ "$(cat "$work/first_status" 2>/dev/null)" = 0 ] || { echo "render_e2e: the program failed, see $work/frame.log" >&2; exit 1; }
args=(--t0 "$t0" --t1 "$t1")
[ "$lamp" = 1 ] && args+=(--lamp 1)
if [ $exporting = 1 ]; then
    r1=$(cat "$work/read_done" 2>/dev/null)
    [ -s "$work/picture_read.npy" ] || { echo "render_e2e: no picture was made, see $work/frame.log and $work/read.log" >&2; exit 1; }
    shown=$work/picture_read.npy
    if grep -q '^READ_PATH memory' "$work/frame.log"; then args+=(--r1 "$r1"); else args+=(--read-log "$work/read.log" --r1 "$r1"); fi
    python3 -c "
import re,sys
v=[int(l.split(',')[1]) for l in open('$work/mem_samples.csv') if l.count(',')==1 and l.split(',')[1].strip().isdigit()]
open('$work/mem_peak.txt','w').write(str(max(v) if v else 0))"
    [ -s "$work/mem_peak.txt" ] && args+=(--peak-mb "$(cat "$work/mem_peak.txt")")
    t2=$(python3 -c "print(max($t1, $r1))")
else
    shown=$work/picture.ppm
    t2=$t1
fi
if [ -n "${card_png:-}" ]; then
    # the card's PNG: wait for the file the read writes after its picture (its size stable), then it is the command's picture
    for i in $(seq 1 100); do [ -s "$work/picture.png" ] && sleep 0.05 && s1=$(stat -c %s "$work/picture.png") && sleep 0.05 && [ "$s1" = "$(stat -c %s "$work/picture.png")" ] && break; sleep 0.05; done
    [ -s "$work/picture.png" ] && cp "$work/picture.png" "$png" || python3 "$here/tools/e2e_png.py" "$shown" "$png" || exit 1
else
    python3 "$here/tools/e2e_png.py" "$shown" "$png" || exit 1
fi
t3=$(now)
args+=(--png-s "$(echo "$t3 - $t2" | bc)")
printf "%s\n" "${args[*]}" > "$work/epochs.txt"
if [ "${E2E_FRAMES:-1}" -gt 1 ]; then
    # the process renders several frames (BOLT_E2E_FRAMES): wait for the last frame's end, cut the log by frame, one stage table a frame (frame 0 the cold one as before)
    for i in $(seq 1 600); do grep -q "^FRAME_END $((E2E_FRAMES - 1)) " "$work/frame.log" && break; sleep 0.5; done
    python3 "$here/tools/e2e_frames.py" "$work/frame.log" "$work/frame" > "$work/frames.txt"
    while read -r k fb fe; do
        if [ "$k" = 0 ]; then
            python3 "$here/tools/e2e_stages.py" "$work/frame_0.log" "${args[@]}" > "$work/frame_0.stages.txt" 2>&1
        else
            python3 "$here/tools/e2e_stages.py" "$work/frame_$k.log" --t0 "$fb" --t1 "$fe" --r1 "$fe" --png-s 0 --lamp 1 > "$work/frame_$k.stages.txt" 2>&1
        fi
        echo "frame $k: $(grep -E "command.s wall" "$work/frame_$k.stages.txt" | awk '{print $NF}') s (stage tables: $work/frame_$k.stages.txt)"
    done < "$work/frames.txt"
fi
python3 "$here/tools/e2e_stages.py" "$work/frame.log" "${args[@]}"
[ $exporting = 1 ] || echo "note: no exporter is built in: the picture is the program's own host read."
echo "picture: $png   logs: $work"
