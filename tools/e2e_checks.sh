#!/bin/bash
# e2e_checks.sh PART OUTDIR [SCENE...]: the checks of the joined tree, one job for the scenes of the survey (default: two_lamps blog_mirror blog_spheres
# workshop reading_room arcade), 480 x 270, one scene after another. Raw logs in OUTDIR/logs, pictures in OUTDIR/pics/TAG/SCENE, the stage table of
# each run beside its log, OUTDIR/PART.done when all have run (each run's exit status in OUTDIR/PART.status).
#   PART host: this machine's CPU only, nothing keyed, no switch, the memory guard of CLAUDE.md: TAG a, a_2, a_3 (24 threads, BIN: read_scene of the
#              merged tree; three runs, the CPU column of the tables), a1080_1..3 (the same at 1920 x 1080) and TAG a1 (one thread, THREADS1 jobs at a
#              time, default 6).
#   PART gpu:  TAG b (kind=formula front=device formula=device, the solve on the host), TAG b1 (the same at one thread with table=host) and r1 (front=device
#              formula=host at one thread: front-7's acceptance compares it with b1), TAG c (front and solve on the device: the solve's program scope_replay, BIN_SCOPE, with the switches of solve_env_final;
#              reading_room: solve_env_nocolour), TAG ch (the one command's switches: the lamp stage, the earlier device path's switches, the hand post, the wire off), TAG c_rs (the same keys and switches by read_scene's own frame stages: the frame's path must give c's picture).
#              CARDSLOT is a command prefix that gives the card (b, b1: one slot, c, c_rs: "--both"); without it CARD (default 0) is the card.
# Environment: BIN (read_scene), BIN_SCOPE (scope_replay), THREADS (24).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
part=$1; out=$2; shift 2
scenes=${*:-${SCENES:-two_lamps blog_mirror blog_spheres workshop reading_room arcade}}
bin=${BIN:?BIN: read_scene.fp32 of the merged tree}
scope=${BIN_SCOPE:-$(dirname "$bin")/scope_replay.fp32}
threads=${THREADS:-24}
cardslot=${CARDSLOT:-}
mkdir -p "$out/logs" "$out/pics" || exit 1
. "$here/tools/solve_env.sh"
now() { date +%s.%N; }
RES_W=${RES_W:-480}; RES_H=${RES_H:-270}
# run TAG SCENE GUARD_KB PREFIX THREADS STYLE BIN KEYS... (the environment as it stands)
run() {
    local tag=$1 scene=$2 guard=$3 prefix=$4 th=$5 style=$6 exe=$7; shift 7
    local log=$out/logs/${tag}_$scene.log t0 t1
    mkdir -p "$out/pics/$tag/$scene"
    t0=$(now)
    if [ "$style" = scope ]; then
        OMP_NUM_THREADS=$th $prefix bash -c 'ulimit -v '"$guard"'; echo LAUNCH_CLOCK $(date +%s.%N); exec '"$exe"' '"$scene"' '"$RES_W $RES_H"' standard 1 '"$out/pics/$tag/$scene"' "$@"' run "$@" > "$log" 2>&1
    else
        OMP_NUM_THREADS=$th $prefix bash -c 'ulimit -v '"$guard"'; echo LAUNCH_CLOCK $(date +%s.%N); exec '"$exe"' '"$scene"' '"$RES_W $RES_H"' "$@" out='"$out/pics/$tag/$scene"' tag='"$tag" run "$@" > "$log" 2>&1
    fi
    echo "$tag $scene exit $?" >> "$out/$part.status"
    t1=$(now)
    echo "WALL $(echo "$t1 - $t0" | bc)" >> "$log"
    python3 "$here/tools/e2e_stages.py" "$log" --t0 "$t0" --t1 "$t1" --wall "$(echo "$t1 - $t0" | bc)" > "${log%.log}.stages.txt" 2>&1
}
rm -f "$out/$part.done" "$out/$part.status"
case $part in
host)
    for s in $scenes; do
        for k in 1 2 3; do
            solve_env_off
            run a$([ $k = 1 ] || echo _$k) "$s" 25000000 "" "$threads" read_scene "$bin"
        done
    done
    # the same at 1920 x 1080 (the CPU column of the tables; the guard raised to what the picture needs: GUARD1080)
    for s in $scenes; do
        for k in 1 2 3; do
            solve_env_off
            RES_W=1920 RES_H=1080 run a1080_$k "$s" ${GUARD1080:-60000000} "" "$threads" read_scene "$bin"
        done
    done
    [ "${ONE_THREAD:-0}" = 1 ] || { touch "$out/$part.done"; exit 0; }
    # one thread: the scenes side by side (the memory guard each), the wall of each is its own
    n=0
    for s in $scenes; do
        ( solve_env_off; run a1 "$s" 25000000 "" 1 read_scene "$bin" ) &
        n=$((n + 1)); [ $((n % ${THREADS1:-6})) = 0 ] && wait
    done
    wait ;;
gpu)
    for s in $scenes; do
        if [ -n "${CARD:-}" ]; then export CUDA_VISIBLE_DEVICES=$CARD; slot=""; both=""; else slot="$cardslot"; both="$cardslot --both"; fi
        solve_env_off
        if [ "${ONLY_C:-0}" = 1 ]; then
            solve_env_off; case $s in reading_room) solve_env_nocolour ;; *) solve_env_final ;; esac
            ( export BOLT_PREPARE=1 BOLT_SCOPE_BUDGET_MB=${E2E_BUDGET_MB:-2560}; run c "$s" 160000000 "$both" "$threads" scope "$scope" kind=formula front=device formula=device )
            continue
        fi
        if [ "${ONLY_CL:-0}" = 1 ]; then
            solve_env_off; case $s in reading_room) solve_env_nocolour ;; *) solve_env_final ;; esac
            ( export BOLT_LAMP_DEVICE=1 BOLT_GPU_READ2=1 BOLT_READ2_PILOT=1 BOLT_READ2_DEPOSIT=1 BOLT_READ2_FOOTPRINT=1 BOLT_PREPARE=1; run cl "$s" 260000000 "$both" "$threads" scope "$scope" kind=formula front=device formula=device )
            continue
        fi
        run b "$s" 160000000 "$slot" "$threads" read_scene "$bin" kind=formula front=device formula=device
        solve_env_off
        if [ "${ONE_THREAD:-0}" = 1 ]; then
            run b1 "$s" 160000000 "$slot" 1 read_scene "$bin" kind=formula front=device formula=device table=host
            solve_env_off
            run r1 "$s" 160000000 "$slot" 1 read_scene "$bin" kind=formula front=device formula=host table=host
            solve_env_off
        fi
        case $s in reading_room) solve_env_nocolour ;; *) solve_env_final ;; esac
        run c "$s" 160000000 "$both" "$threads" scope "$scope" kind=formula front=device formula=device
        # the same again (the device solve's own run-to-run difference), and with the lamp worker's stage and the earlier device path's switch of the lamp end and the
        # read's maps (BOLT_LAMP_DEVICE, BOLT_GPU_READ2): the picture must differ from c no more than c2 does
        run c2 "$s" 160000000 "$both" "$threads" scope "$scope" kind=formula front=device formula=device
        ( export BOLT_LAMP_DEVICE=1 BOLT_GPU_READ2=1 BOLT_READ2_PILOT=1 BOLT_READ2_DEPOSIT=1 BOLT_READ2_FOOTPRINT=1; run cl "$s" 260000000 "$both" "$threads" scope "$scope" kind=formula front=device formula=device )
        # ch: what the one command runs: cl with the hand worker's post of the solve's results and the operators' wire off, the pool at the command's 2560 MB
        ( export BOLT_LAMP_DEVICE=1 BOLT_GPU_READ2=1 BOLT_READ2_PILOT=1 BOLT_READ2_DEPOSIT=1 BOLT_READ2_FOOTPRINT=1 BOLT_PREPARE=1 BOLT_HAND_POST=1 BOLT_OPERATOR_WIRE=0 BOLT_PREPARE_EARLY=1 BOLT_SCOPE_BUDGET_MB=2560; run ch "$s" 260000000 "$both" "$threads" scope "$scope" kind=formula front=device formula=device )
        run c_rs "$s" 160000000 "$both" "$threads" read_scene "$bin" kind=formula front=device formula=device
    done ;;
esac
touch "$out/$part.done"
