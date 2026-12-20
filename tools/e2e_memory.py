#!/usr/bin/env python3
"""e2e_memory.py WORKDIR...: the card's memory by stage for runs of tools/render_e2e.sh (WORKDIR holds frame.log with its SCOPE_CLOCK stamps and mem_samples.csv, the
card's memory in use sampled every 50 ms by nvidia-smi). For each interval between stamps: the memory in use at its end, the most in it, and the change from the end of
the one before (the stage that ran in the interval holds that much more, or has given that much back: the card is the process's alone). Beside them the stages' own
counters from the log (the front end's pool marks, the exporter's held memory and the read's ask). One table a run; the last line the run's peak."""
import datetime, re, sys

STAMPS = [("frame_begin", "the scene made by the program (host), the card's start by the solve's preparation thread"),
          ("scene_made", "the scene made; the device front end's call (context, tables, cut, assembly)"),
          ("front_made", "the formula stage (patches, tau, operator: the front end's pool)"),
          ("formula_end", "the cells' ray parts, binding the frame"),
          ("frame_end", "the lamp end and the read maps (the lamp stage's maps)"),
          ("stages_end", "the solve's pass set-up and the scene's tables (resident::prepare)"),
          ("tables_end", "the scope: channels, kept relation, loop, correction (the solve's budget pool, its solver)"),
          ("scope_end", "the readout: the card given back, the sections, the read's upload and read"),
          ("readout_end", "")]

def clocks(text):
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"SCOPE_CLOCK (\w+) ([\d.]+)", text)}

def samples(path):
    out = []
    for line in open(path, errors="replace"):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            out.append((t, int(float(parts[1]))))
        except ValueError:
            pass
    return out

def one(work):
    text = open(work + "/frame.log", errors="replace").read()
    c = clocks(text)
    at = re.search(r"EXPORT_AT ms_after_scope=([\d.]+)", text)
    if "readout_end" not in c and at and "scope_end" in c:
        c["readout_end"] = c["scope_end"] + float(at.group(1)) / 1000
    s = samples(work + "/mem_samples.csv")
    print("| interval (what runs in it) | at its end, MiB | most in it, MiB | change from the one before, MiB |")
    print("|---|---|---|---|")
    prev = None
    peak = max((m for _, m in s), default=0)
    first = s[0][1] if s else 0
    for k in range(len(STAMPS) - 1):
        a, b = STAMPS[k][0], STAMPS[k + 1][0]
        if a not in c or b not in c:
            continue
        inside = [m for t, m in s if c[a] <= t <= c[b]]
        end = [m for t, m in s if t <= c[b]]
        if not inside or not end:
            continue
        now = end[-1]
        print("| %s | %d | %d | %s |" % (STAMPS[k][1], now, max(inside), ("%+d" % (now - prev)) if prev is not None else "from %d (the card before the run)" % first))
        prev = now
    for pat in (r"EXPORT_DEVICE held_mb=(\d+) of (\d+)", r"READ_PATH (\w+): the card has (\d+) MB free, the read asks (\d+) MB"):
        m = re.search(pat, text)
        if m:
            print("\n" + m.group(0))
    m = re.search(r"the device pool's high marks: used (\d+) MiB, reserved (\d+) MiB", text)
    if m:
        print("the front end's pool: used %s MiB, reserved %s MiB (its high marks)" % m.groups())
    print("\npeak of the run: %d MiB" % peak)

for w in sys.argv[1:]:
    print("### " + w)
    one(w)
