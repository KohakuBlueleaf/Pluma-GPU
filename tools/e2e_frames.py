#!/usr/bin/env python3
"""e2e_frames.py LOG OUTPREFIX: a log of a process that rendered several frames (BOLT_E2E_FRAMES) cut at its FRAME_BEGIN lines into OUTPREFIX_K.log (K from 0),
each given a LAUNCH_CLOCK line of its own (the frame's begin); prints one line a frame: K begin end (epoch seconds; end = the FRAME_END stamp, the moment the
frame's picture is made)."""
import re, sys
log, prefix = sys.argv[1:3]
lines = open(log, errors="replace").read().split("\n")
segs, cur, k = {}, [], -1
for l in lines:
    m = re.match(r"FRAME_BEGIN (\d+) ([\d.]+)", l)
    if m:
        if k >= 0:
            segs[k] = cur
        k = int(m.group(1))
        cur = ["LAUNCH_CLOCK " + m.group(2)] if k > 0 else []
        cur.append(l)
        continue
    cur.append(l)
if k >= 0:
    segs[k] = cur
for k, seg in sorted(segs.items()):
    open("%s_%d.log" % (prefix, k), "w").write("\n".join(seg) + "\n")
    t0 = next((float(m.group(1)) for l in seg for m in [re.match(r"FRAME_BEGIN \d+ ([\d.]+)", l)] if m), None)
    t1 = next((float(m.group(1)) for l in seg for m in [re.match(r"FRAME_END \d+ ([\d.]+)", l)] if m), None)
    print(k, t0, t1)
