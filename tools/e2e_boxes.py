#!/usr/bin/env python3
"""e2e_boxes.py SCENE=WORKDIR ...: the stage tables of runs of tools/render_e2e.sh (WORKDIR: its folder of the scene, with frame.log and epochs.txt) folded into the nine
boxes of the report's figure, one column a scene, the nine adding up to the command's wall; under them the card's start as its own line and the rows that are outside
the frame (the process's launch and start, load_scene, the PNG, the exit), with the frame's wall without them as well as with them. Markdown on stdout."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, args = [sys.argv[0]], sys.argv[1:]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e2e_table.py")).read().replace("\nmain()\n", "\n"))

BOXES = [
    ("1 scene load and cut (with the launch, the start and load_scene)", ["path", "launch", "start", "scene_prog", "scene", "front_other"]),
    ("2 assembly and the transfer table", ["assembly", "front_call"]),
    ("3 the cells' own stage (with the binding, the formula stage's other, the ray parts)", ["cells", "formula_other", "rays", "bind"]),
    ("4 channels", ["channels"]),
    ("5 the lamp end and the maps", ["lamp", "maps"]),
    ("6 the kept relation (with the preparation and the scope's other)", ["stages_other", "pass_setup", "tables", "moments_setup", "before_other", "kept", "scope_other"]),
    ("7 the loop and the correction", ["loop", "correction"]),
    ("8 from the solve to the read (the host's solve, differences, the Reader's preparation, the sections)", ["between", "differences", "prep", "container", "readout_other"]),
    ("9 the read (upload, preparation, the read, the picture to the host) with the PNG and the exit", ["m_load", "m_prepare", "m_read", "m_down", "read", "files", "r_launch", "r_start", "r_load", "r_prepare", "r_read", "r_down", "r_other", "teardown", "exit", "png", "other"]),
]
OUTSIDE = [("the process's launch and start (the slot, the binary's load)", ["launch", "start"]), ("load_scene (the scene made by the program)", ["scene_prog"]),
           ("the PNG", ["png"]), ("the process's exit", ["exit"])]

def folded(rows, keys):
    return sum((r[2] or 0.0) for r in rows if r[0] in keys)

scenes = [a.split("=", 1) for a in args]
data = {}
for name, d in scenes:
    rows, wall = of_dir(d, True)
    log = open(os.path.join(d, "frame.log"), errors="replace").read()
    m = re.search(r"PREPARE took_ms=([\d.]+)", log)
    peak = None
    try:
        peak = int(open(os.path.join(d, "mem_peak.txt")).read().split()[0])
    except Exception:
        pass
    data[name] = (rows, wall, float(m.group(1)) / 1000 if m else None, peak)
names = [n for n, _ in scenes]
out = ["| box, s | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
for title, keys in BOXES:
    out.append("| %s | %s |" % (title, " | ".join("%.2f" % folded(data[n][0], keys) for n in names)))
out.append("| **the nine added** | %s |" % " | ".join("**%.2f**" % sum(folded(data[n][0], k) for _, k in BOXES) for n in names))
out.append("| **the command's wall** | %s |" % " | ".join("**%.2f**" % data[n][1] for n in names))
out.append("| of the rows, those in no box (a key the table does not know) | %s |" % " | ".join(
    "%.2f" % (sum((r[2] or 0.0) for r in data[n][0]) - sum(folded(data[n][0], k) for _, k in BOXES)) for n in names))
out.append("")
out.append("| the card's start and what is outside the frame, s | " + " | ".join(names) + " |")
out.append("|---|" + "---|" * len(names))
out.append("| the card's start (context creation and the modules' loading, once, at the process's first CUDA call; it runs beside box 1 and is inside it) | %s |" % " | ".join(
    "%.2f" % data[n][2] if data[n][2] is not None else "" for n in names))
for title, keys in OUTSIDE:
    out.append("| outside the frame: %s | %s |" % (title, " | ".join("%.2f" % folded(data[n][0], keys) for n in names)))
out.append("| outside the frame, together | %s |" % " | ".join("%.2f" % sum(folded(data[n][0], k) for _, k in OUTSIDE) for n in names))
out.append("| **the frame's wall without them** | %s |" % " | ".join("**%.2f**" % (data[n][1] - sum(folded(data[n][0], k) for _, k in OUTSIDE)) for n in names))
out.append("| **the frame's wall with them (the command's)** | %s |" % " | ".join("**%.2f**" % data[n][1] for n in names))
out.append("| the card's memory, peak, MiB | %s |" % " | ".join(str(data[n][3] or "") for n in names))
print("\n".join(out))
