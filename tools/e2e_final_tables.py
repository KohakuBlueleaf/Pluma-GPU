#!/usr/bin/env python3
"""e2e_final_tables.py RUNS OUTDIR RES: one file of a resolution with all six scenes side by side: the stage's name, where it ran, and for each scene the seconds of
the median run (of the runs RUNS/work_k1 ...: the run whose wall is the median), the rows added, the command's wall, the walls of all runs and the card's memory
peak (nvidia-smi every 50 ms, the largest of the runs). Writes OUTDIR/stages_RES.md."""
import glob, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0]] + sys.argv[1:]
runs, out, res = sys.argv[1:4]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e2e_table.py")).read().replace("\nmain()\n", "\n")
exec(src)
SCENES = ["two_lamps", "blog_mirror", "blog_spheres", "workshop", "reading_room", "arcade"]
dirs = sorted([d for d in glob.glob(os.path.join(runs, "work_k*")) if os.path.isdir(d)])
data, walls, peaks = {}, {}, {}
for s in SCENES:
    runs_of = [of_dir(os.path.join(d, "%s_%s" % (s, res)), True) for d in dirs]
    med, ws = median_of(runs_of)
    data[s] = {r[0]: (r[1], r[2], r[3]) for r in med[0]}
    walls[s] = (med[1], ws)
    pk = []
    for d in dirs:
        try:
            pk.append(int(open(os.path.join(d, "%s_%s" % (s, res), "mem_peak.txt")).read().split()[0]))
        except Exception:
            pass
    peaks[s] = pk
labels = {}
where = {}
for s in SCENES:
    for k, (lab, sec, wh) in data[s].items():
        labels.setdefault(k, lab)
        where.setdefault(k, wh)
lines = ["| %s, s (median of %d runs) | where | %s |" % (res, len(dirs), " | ".join(SCENES)), "|---|---|" + "---|" * len(SCENES)]
for k in ORDER:
    if k not in labels:
        continue
    cells = []
    for s in SCENES:
        v = data[s].get(k)
        cells.append("%.2f" % (v[1] or 0.0) if v else "")
    lines.append("| %s | %s | %s |" % (labels[k], where[k], " | ".join(cells)))
lines.append("| the rows added | | %s |" % " | ".join("**%.2f**" % sum((v[1] or 0.0) for v in data[s].values()) for s in SCENES))
lines.append("| the command's wall (the median run) | | %s |" % " | ".join("**%.2f**" % walls[s][0] for s in SCENES))
lines.append("| the walls of all runs | | %s |" % " | ".join(", ".join("%.2f" % w for w in walls[s][1]) for s in SCENES))
lines.append("| the card's memory, peak (MiB, the largest of the runs) | | %s |" % " | ".join(str(max(peaks[s])) if peaks[s] else "" for s in SCENES))
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "stages_%s.md" % res), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[-4:]))
