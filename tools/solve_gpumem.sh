#!/bin/bash
# solve_gpumem.sh ROOT_PID OUT_FILE: every 0.25 s the device memory (MiB, nvidia-smi) of ROOT_PID and its descendants; the last line of OUT_FILE is "peak MiB".
root=$1; out=$2; peak=0; : > "$out"
while kill -0 "$root" 2>/dev/null; do
    mine=$(ps -e -o pid=,ppid= | awk -v r="$root" '{p[$1]=$2} END {for (i in p) {j=i; while (j in p && j!=r && j!=1) j=p[j]; if (j==r) print i}}')
    now=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v m="$mine" 'BEGIN{n=split(m,a,"\n"); for(i=1;i<=n;i++) s[a[i]]=1} ($1 in s){t+=$2} END{print t+0}')
    [ "$now" -gt "$peak" ] && peak=$now
    sleep 0.25
done
echo "peak $peak" >> "$out"
