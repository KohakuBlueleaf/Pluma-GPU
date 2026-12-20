#!/usr/bin/env python3
"""profile_host.py ROOT: the host's CUDA calls inside the frame of every run of the sets A, B, C and D: for each call name its count and the time the calls took (the sum of their durations),
largest first; calls that wait for the card and calls that do not (allocation, launch). Writes ROOT/summary/host_calls.txt."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_lib as P  # noqa: E402
import profile_summary as S  # noqa: E402

root = sys.argv[1].rstrip("/")
out = ["The host's CUDA calls inside the frame (from the frame's first launch to its last launch, under the tracer). For each run: the calls by name, count and the time the calls took added",
       "(a call that waits for the card, such as a synchronise or a copy to the host, takes the time of the work it waits for; a launch or an allocation takes the host's own time).", ""]
for setkey, folder, rtag, title in S.SETS:
    scenes = S.CLIPPED if setkey == "D" else S.SIX
    out.append("%s: %s" % (setkey, title))
    for scene in scenes:
        path = "%s/%s/%s_nsys.sqlite" % (root, folder, scene)
        if not os.path.exists(path):
            continue
        run = P.Run(path)
        pre, fr = run.frame()
        first, last = fr[0]["start"], max(k["end"] for k in fr)
        calls = {}
        for s, e, n in run.db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start >= ? and end <= ?", (first, last)):
            name = run.names.get(n, str(n)).split("_v")[0]
            c, t = calls.get(name, (0, 0))
            calls[name] = (c + 1, t + (e - s))
        out.append("  %-13s " % scene + ", ".join("%s %d x %.2f ms" % (n, c, t / 1e6) for n, (c, t) in sorted(calls.items(), key=lambda x: -x[1][1])[:8]))
    out.append("")
open(root + "/summary/host_calls.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
