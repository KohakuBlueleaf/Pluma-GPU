#!/bin/bash
# e2e_exit_check.sh OUTDIR [SCENE]: what leaving a process without its exit does to its outputs. The command (tools/render_e2e.sh, the read started beside the
# first process and left as soon as its picture is closed) with E2E_CHECK_EXIT=1 keeps the md5 of the container when the first process says it is complete and
# the md5 of the picture when the read is left; both are compared with the files as they are at the end. Then the read of that container by read_gpu three
# times: left like that, and twice by its own exit: the three pictures' md5 (the same container; the read's own run-to-run difference, if any, is seen).
here=$(cd "$(dirname "$0")/.." && pwd)
out=$1; scene=${2:-blog_spheres}
mkdir -p "$out"
GUARD=${GUARD:-260000000} E2E_CHECK_EXIT=1 BOLT_LAMP_DEVICE=1 E2E_WORK="$out/work" "$here/tools/render_e2e.sh" "$scene" 480 270 "$out/exit_check.png" > "$out/exit_check_run.txt" 2>&1
w=$out/work/${scene}_480x270
{
    echo "container at ready:  $(cat "$w/bcu_at_ready.md5")"
    echo "container at the end: $(md5sum "$w/frame.bcu")"
    echo "picture at the kill:  $(cat "$w/npy_at_kill.md5")"
    echo "picture at the end:   $(md5sum "$w/picture_read.npy")"
    echo "the first process's memory as it ended: $(tr '\n' ' ' < "$w/first_vm.txt")"
} > "$out/exit_check.txt"
for k in 1 2; do
    ${CARDSLOT:-} bash -c "ulimit -v ${GUARD:-260000000}; exec ${READ_GPU} $w/frame.bcu 480 270 --reader=flight --preset=lowest --device=0 --npy=$out/again_$k.npy" > "$out/again_$k.log" 2>&1
    echo "the read again, by its own exit ($k): $(md5sum "$out/again_$k.npy")" >> "$out/exit_check.txt"
done
rm -f "$w/frame.bcu"
touch "$out/exit_check.done"
