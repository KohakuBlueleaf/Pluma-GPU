#!/usr/bin/env python3
"""e2e_table.py SCENE DEVICE_DIR LAMP_DIR CPU_LOG: the one table of a scene: the stages in order, their seconds on the card (DEVICE_DIR: a run of
tools/render_e2e.sh) and on the card with BOLT_LAMP_DEVICE=1 (LAMP_DIR), each with where it ran, and on the CPU alone (CPU_LOG: a run of read_scene on the
host, tools/e2e_checks.sh host); the rows add up to the command's wall in each column. A directory "-" leaves its column out."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_stages as st

ORDER = ["path", "launch", "start", "scene_prog", "scene", "assembly", "front_call", "cells", "formula_other", "rays", "bind", "front_other", "lamp", "maps", "stages_other", "pass_setup", "tables", "moments_setup", "before_other", "channels", "kept", "loop", "correction",
         "scope_other", "between", "differences", "prep", "container", "m_load", "m_prepare", "m_read", "m_down", "readout_other", "read", "files", "exit", "r_launch", "r_start", "r_load",
         "r_prepare", "r_read", "r_down", "r_other", "teardown", "png", "other"]

def of_dir(d, lamp=False):
    if d == "-":
        return None, None
    args = open(os.path.join(d, "epochs.txt")).read().split()
    opt = {}
    i = 0
    while i < len(args):
        opt[args[i]] = args[i + 1]
        i += 2
    t0, t1 = float(opt["--t0"]), float(opt["--t1"])
    r1 = float(opt["--r1"]) if "--r1" in opt else None
    png = float(opt.get("--png-s", "0"))
    read_log = os.path.join(d, os.path.basename(opt["--read-log"])) if "--read-log" in opt else None   # (the logs may have been copied)
    rows = st.rows_of(os.path.join(d, "frame.log"), t0, t1, png, read_log, None, r1, None, lamp)
    return rows, max(x for x in (r1, t1) if x is not None) + png - t0

def of_cpu(log):
    wall = None
    for line in open(log, errors="replace"):
        if line.startswith("WALL "):
            wall = float(line.split()[1])
    return st.rows_of(log, wall=wall), wall

def median_of(items):
    """the item (rows, wall) whose wall is the median of the walls"""
    order = sorted(items, key=lambda x: x[1])
    return order[len(order) // 2], [round(x[1], 2) for x in order]

def main():
    scene, res, card_dirs, cpu_logs = sys.argv[1:5]
    before_dirs = sys.argv[5] if len(sys.argv) > 5 else "-"   # the same runs of the order before (the e2e-5 column beside "now")
    card, card_walls = median_of([of_dir(os.path.join(d, scene + "_" + res), True) for d in card_dirs.split(",")])
    cols = [("card with the lamp stage", card[0], card[1], card_walls)]
    if before_dirs != "-":
        before, before_walls = median_of([of_dir(os.path.join(d, scene + "_" + res), True) for d in before_dirs.split(",")])
        cols.append(("e2e-5", before[0], before[1], before_walls))
    if cpu_logs != "-":
        cpu, cpu_walls = median_of([of_cpu(l) for l in cpu_logs.split(",")])
        cols.append(("CPU alone, 24 threads", cpu[0], cpu[1], cpu_walls))
    labels = {}
    for name, rows, wall, walls in cols:
        for key, label, sec, wh in rows:
            labels.setdefault(key, label)
    heads = ["now: card + lamp stage, s | where"] + [c[0] + ", s" for c in cols[1:]]
    print("| %s %s | %s |" % (scene, res, " | ".join(heads)))
    print("|---|---|---|" + "---|" * (len(cols) - 1))
    for key in ORDER:
        if key not in labels:
            continue
        line = "| %s |" % labels[key]
        r = [x for x in cols[0][1] if x[0] == key]
        line += (" %.2f | %s |" % (r[0][2] or 0.0, r[0][3])) if r else " | |"
        for c in cols[1:]:
            r = [x for x in c[1] if x[0] == key]
            line += (" %.2f |" % (r[0][2] or 0.0)) if r else " |"
        print(line)
    print("| the rows added | **%.2f** | |%s" % (sum(x[2] or 0.0 for x in cols[0][1]), "".join(" **%.2f** |" % sum(x[2] or 0.0 for x in c[1]) for c in cols[1:])))
    print("| the command's wall (the median run) | **%.2f** | |%s" % (cols[0][2], "".join(" **%.2f** |" % c[2] for c in cols[1:])))
    def peaks_of(dirs):
        peaks = []
        for d in dirs.split(","):
            try:
                peaks.append(int(open(os.path.join(d, scene + "_" + res, "mem_peak.txt")).read().split()[0]))
            except Exception:
                pass
        return peaks
    paths = []
    for d in card_dirs.split(","):
        try:
            paths.append(re.search(r"READ_PATH (\w+)", open(os.path.join(d, scene + "_" + res, "frame.log"), errors="replace").read()).group(1))
        except Exception:
            pass
    print("\nthe read's path in the three runs: %s; the card's memory in use (nvidia-smi, every 50 ms), peak of each run: now %s MiB%s" % (
        paths, peaks_of(card_dirs), ("; e2e-5 %s MiB" % peaks_of(before_dirs)) if before_dirs != "-" else ""))
    print("\nwalls of the three runs: now %s%s" % (cols[0][3], "".join("; %s %s" % (c[0], c[3]) for c in cols[1:])))

main()
