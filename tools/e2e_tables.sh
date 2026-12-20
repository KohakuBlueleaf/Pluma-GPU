#!/bin/bash
# e2e_tables.sh OUTDIR [SCENE...]: the one command (tools/render_e2e.sh) for each scene of the survey on the card with BOLT_LAMP_DEVICE=1 (the lamp stage:
# the main column), at 480 x 270 and at 1920 x 1080, three runs each (OUTDIR/work_kK/SCENE_WxH: logs, epochs; the picture OUTDIR/png/SCENE_WxH.png is the
# last run's). OUTDIR/tables.done when all have run, each run's exit in OUTDIR/tables.status. CARDSLOT is a command prefix that gives the card (a whole
# card: the solve's memory); GUARD defaults to 260000000 kB (the lamp stage's address space, measured). reading_room takes the final configuration
# without the colour loop and the packed rounds. Environment as render_e2e.sh.
here=$(cd "$(dirname "$0")/.." && pwd)
out=$1; shift
scenes=${*:-two_lamps blog_mirror blog_spheres workshop reading_room arcade}
mkdir -p "$out/png"
rm -f "$out/tables.done" "$out/tables.status"
for s in $scenes; do
    nc=0; [ "$s" = reading_room ] && nc=1
    # PRESETS="scene=P9 scene=P7 ...": the read's preset of a scene (default lowest)
    pr=lowest; for kv in ${PRESETS:-}; do [ "${kv%%=*}" = "$s" ] && pr=${kv#*=}; done
    for res in "480 270" "1920 1080"; do
        set -- $res; w=$1; h=$2
        [ -n "${ONLY_RES:-}" ] && [ "${w}x$h" != "$ONLY_RES" ] && continue
        for k in $(seq 1 ${RUNS:-3}); do
            GUARD=${GUARD:-260000000} E2E_PRESET=$pr E2E_NOCOLOUR=$nc BOLT_LAMP_DEVICE=1 E2E_WORK="$out/work_k$k" "$here/tools/render_e2e.sh" "$s" $w $h "$out/png/${s}_${w}x$h.png" > "$out/work_k$k.$s.${w}x$h.txt" 2>&1
            echo "$s ${w}x$h run $k exit $?" >> "$out/tables.status"
            rm -f "$out/work_k$k/${s}_${w}x$h/frame.bcu"
            sleep 4   # (the first process of the last run is still ending: its teardown holds the card)
            if [ -n "${BEFORE_EXPORT:-}" ]; then
                # the build of the order before, run beside each run at the same time of the machine's load (without the hand post and with the wire as that order had it, BEFORE_HAND=0; its pool at the command's 2560 MB)
                E2E_HAND=${BEFORE_HAND:-0} E2E_BUDGET_MB=${BEFORE_BUDGET_MB:-2560} E2E_EXPORT="$BEFORE_EXPORT" GUARD=${GUARD:-260000000} E2E_NOCOLOUR=$nc BOLT_LAMP_DEVICE=1 E2E_WORK="$out/before_k$k" "$here/tools/render_e2e.sh" "$s" $w $h "$out/png/before_${s}_${w}x$h.png" > "$out/before_k$k.$s.${w}x$h.txt" 2>&1
                echo "before $s ${w}x$h run $k exit $?" >> "$out/tables.status"
                rm -f "$out/before_k$k/${s}_${w}x$h/frame.bcu"
                sleep 4
            fi
        done
    done
done
touch "$out/tables.done"
