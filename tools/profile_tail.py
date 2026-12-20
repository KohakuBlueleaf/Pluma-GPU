#!/usr/bin/env python3
"""profile_tail.py ROOT: for every scene of the sets A, B and C, the last stretch of the frame: from the first launch of the tail raygen (the walk of the last lines) to the last launch: its length, its share of the
frame, what runs in it, and the sampler's means over it. Writes ROOT/summary/tail_stretch.txt."""
import bisect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_lib as P  # noqa: E402
import profile_summary as S  # noqa: E402

root = sys.argv[1].rstrip("/")
out = ["The last stretch of the frame: from the first launch of the tail raygen (the walk of the last lines, one OptiX launch with few threads) to the frame's last launch.",
       "'in the stretch' lists the kernels with their time added, largest first. Sampler means are percents of the card's peak over the stretch. In B (four repetitions overlapping) the first tail launch is the first repetition's, so the stretch holds the other repetitions' work too.", ""]
for setkey, folder, rtag, title in S.SETS:
    if setkey == "D":
        continue
    out += ["%s: %s" % (setkey, title), "%-13s %9s %9s %7s %8s %8s %8s %8s  %s" % ("scene", "frame ms", "stretch", "% frame", "SMs act", "SM issue", "warps", "no kernel", "in the stretch (ms)")]
    for scene in S.SIX:
        path = "%s/%s/%s_nsys.sqlite" % (root, folder, scene)
        if not os.path.exists(path):
            continue
        run = P.Run(path)
        pre, fr = run.frame()
        sg = None
        excl = (sg[1] - sg[0]) if sg else 0
        first, last = fr[0]["start"], max(k["end"] for k in fr)
        tails = [k for k in fr if k["ray"] == "raygen tail"]
        if not tails:
            continue
        t0 = tails[0]["start"]
        part = [k for k in fr if k["end"] > t0]
        length = last - t0
        frame = last - first - excl
        sp = "%s/sampler/%s_%s.sqlite" % (root, setkey, scene)
        means = "%8s %8s %8s %8s" % ("-", "-", "-", "-")
        if os.path.exists(sp):
            srun = P.Run(sp)
            spre, sfr = srun.frame()
            st = [k for k in sfr if k["ray"] == "raygen tail"]
            if st:
                a, b = st[0]["start"], max(k["end"] for k in sfr)
                d = S.sample_frame(sp, sfr, (a, b))
                busy = P.merge([(k["start"], k["end"]) for k in sfr if k["end"] > a])
                idle = 100.0 * (1.0 - sum(min(y, b) - max(x, a) for x, y in busy) / (b - a))
                if d:
                    g = lambda n: d["mean"].get(n, 0.0)
                    means = "%8.1f %8.1f %8.1f %8.1f" % (g(S.WANT[1]), g(S.WANT[2]), g(S.WANT[3]), idle)
        tot = {}
        for k in part:
            tot[k["label"]] = tot.get(k["label"], 0) + k["dur"]
        top = ", ".join("%s %.2f" % (n, v / 1e6) for n, v in sorted(tot.items(), key=lambda x: -x[1])[:5])
        out.append("%-13s %9.1f %9.1f %6.1f%% %s  %s" % (scene, frame / 1e6, length / 1e6, 100.0 * length / frame, means, top))
    out.append("")
open(root + "/summary/tail_stretch.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
