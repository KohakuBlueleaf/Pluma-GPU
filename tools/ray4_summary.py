#!/usr/bin/env python3
"""ray4_summary.py ROOT: from the records of ROOT (g1, g2, g4: run_round.py of Ray at those g; census: the census build's logs; sampler: the hardware sampler at g = 4; ncu: the five largest kernels of
reading_room and arcade at g = 4), the plain tables of ROOT/summary: frame.txt, cost_per_line.txt, kernels_SCENE_gG.txt, timeline_SCENE_g4.txt, steps_SCENE_gG.txt, census_SCENE_gG.txt,
ncu_SCENE_g4.txt. Run where the records are."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_lib as P  # noqa: E402
import profile_summary as S  # noqa: E402

SCENES = ["reading_room", "workshop", "arcade", "blog_spheres"]
GS = (1, 2, 4)
CLASSES = ["camera lines", "lattice lines of a camera event (depth 1)", "after them, depth 2", "after them, depth 3 to 4", "after them, depth 5 to 8", "after them, depth 9 and more",
           "sharp branches of the camera's events (depth 1)", "after them, depth 2", "after them, depth 3 to 4", "after them, depth 5 to 8", "after them, depth 9 and more"]
SHORT_US = 4.0  # a launch that takes less than this is counted as one that has nothing to do (the card's floor for a launch is about 2 to 3 us)


def ms(ns):
    return ns / 1e6


def stage_table(path):
    t = open(path).read()
    return {m.group(1): (int(m.group(2)), int(m.group(3)), float(m.group(5))) for m in S.STAGE_RE.finditer(t)}, t


def lines_walked(path):
    st, _ = stage_table(path)
    return st["walk"][1] if "walk" in st else 0


def census_lines(path):
    out = {}
    for l in open(path):
        m = re.match(r"CENSUS class (\d+) lines (\d+) events (\d+) ended (\d+) empty (\d+) shell (\d+) other (\d+) light ([\d.]+) negative ([\d.]+) throughput ([\d.]+)", l)
        if m:
            out[int(m.group(1))] = [int(m.group(i)) for i in range(2, 8)] + [float(m.group(i)) for i in range(8, 11)]
    return out


def step_lines(path):
    steps, readings = [], []
    for l in open(path):
        m = re.match(r"STEP (\d+) took (\d+) \(camera (\d+)\) filled (\d+) pool (\d+) owed (\d+) next (\d+)", l)
        if m:
            steps.append(tuple(int(m.group(i)) for i in range(1, 8)))
        m = re.match(r"READING slots (\d+)", l)
        if m:
            readings.append(int(m.group(1)))
    return steps, readings


def quantiles(v):
    v = sorted(v)
    if not v:
        return "-"
    q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
    return "min %d, quartiles %d / %d / %d, max %d" % (v[0], q(0.25), q(0.5), q(0.75), v[-1])


def main():
    root = sys.argv[1].rstrip("/")
    out_dir = root + "/summary"
    os.makedirs(out_dir, exist_ok=True)
    frame = ["Where the frame of Ray goes (Ray, shell 2, reps 1, 1920 x 1080, one RTX 3090 with nothing else on it). g = 1, 2, 4; reading_room, workshop, arcade, blog_spheres.",
             "read ms = the host's wall time of the read, median of three runs; the trace's numbers come from a run under the tracer. 'lines walked' = the items of the stage walk of the profile run.",
             "Frame under the trace: the read's first step to the last launch."]
    cost = ["Cost of the kernels a million lines walked, at g = 1, 2 and 4 (the kernel's launches added over the frame, from the trace, over the lines walked of the profile run).",
            "'ratio' = g=4 over g=1 of the ms a million lines: near 1 the kernel costs the same a line whatever g; above 1 it grows a line; below 1 it shrinks a line. Only kernels above 0.5 % of the frame at some g.", ""]
    data = {}
    for scene in SCENES:
        for g in GS:
            folder = "%s/g%d" % (root, g)
            runs, stages, held = S.read_logs(folder, scene)
            st, text = stage_table("%s/%s_profile.log" % (folder, scene))
            run = P.Run("%s/%s_nsys.sqlite" % (folder, scene))
            pre, fr = run.frame()
            first, last, busy, gaps = P.busy_and_gaps(fr)
            totals = {}
            for k in fr:
                c, t = totals.get(k["label"], (0, 0))
                totals[k["label"]] = (c + 1, t + k["dur"])
            data[(scene, g)] = {"runs": runs, "stages": st, "held": held, "totals": totals, "window": last - first, "busy": sum(b - a for a, b in busy), "lines": lines_walked("%s/%s_profile.log" % (folder, scene)),
                                "run": run, "fr": fr, "pre": pre, "first": first, "last": last}
    # frame.txt
    for scene in SCENES:
        frame += ["", "=" * 120, scene, "=" * 120]
        frame.append("%-4s %9s %8s %8s %8s %9s | %10s %10s | %9s %9s %9s | %s" % ("g", "read ms", "run 1", "run 2", "run 3", "prep ms", "lines", "lines/pixel", "frame ms", "no kernel", "% frame", "memory held MB"))
        for g in GS:
            d = data[(scene, g)]
            reads = sorted(r[2] for r in d["runs"])
            row = "%-4d %9.1f %8s %8s %8s %9.0f | %10d %10.2f | %9.1f %9.1f %8.1f%% | %s" % (g, reads[len(reads) // 2] * 1e3, *["%.1f" % (r[2] * 1e3) for r in d["runs"]], sorted(r[1] for r in d["runs"])[len(d["runs"]) // 2] * 1e3,
                                                                                         d["lines"], d["lines"] / 2073600.0, ms(d["window"]), ms(d["window"] - d["busy"]), 100.0 * (d["window"] - d["busy"]) / d["window"], "%.0f" % d["held"] if d["held"] else "?")
            frame.append(row)
        frame.append("")
        names = []
        for g in GS:
            for n in data[(scene, g)]["stages"]:
                if n not in names:
                    names.append(n)
        frame.append("Stages of the read (ms of the profile run; each stage is waited for; calls in brackets):")
        frame.append("%-34s" % "stage" + "".join("%18s" % ("g = %d" % g) for g in GS))
        for n in names:
            if all(data[(scene, g)]["stages"].get(n, (0, 0, 0.0))[2] < 0.1 for g in GS):
                continue
            frame.append("%-34s" % n[:34] + "".join("%18s" % ("%.2f (%d)" % (data[(scene, g)]["stages"][n][2], data[(scene, g)]["stages"][n][0]) if n in data[(scene, g)]["stages"] else "-") for g in GS))
        # sampler at g = 4
        sp = "%s/sampler/g4_%s.sqlite" % (root, scene)
        if os.path.exists(sp):
            srun = P.Run(sp)
            spre, sfr = srun.frame()
            sf, sl, sb, sg = P.busy_and_gaps(sfr)
            samp = S.sample_frame(sp, sfr, (sf, sl))
            if samp:
                idle = 100.0 * (1.0 - sum(b - a for a, b in sb) / (sl - sf))
                frame.append("")
                frame.append("The hardware sampler over the frame at g = 4 (means, %% of the card's peak): no kernel on the card %.1f %% | " % idle + " | ".join("%s %.1f" % (S.SHORT[S.WANT.index(w)], samp["mean"][w]) for w in samp["want"]))
                data[(scene, 4)]["samp"] = samp
    open(out_dir + "/frame.txt", "w").write("\n".join(frame) + "\n")
    # cost per line
    for scene in SCENES:
        cost += ["== " + scene, "%-34s %s" % ("kernel", "".join("%26s" % ("g = %d (ms, ms/Mline)" % g) for g in GS)) + "%9s %s" % ("ratio", "")]
        labels = set()
        for g in GS:
            d = data[(scene, g)]
            for l, (c, t) in d["totals"].items():
                if t > 0.005 * d["window"]:
                    labels.add(l)
        order = sorted(labels, key=lambda l: -data[(scene, 4)]["totals"].get(l, (0, 0))[1])
        for l in order:
            cells = []
            per = []
            for g in GS:
                d = data[(scene, g)]
                c, t = d["totals"].get(l, (0, 0))
                p = ms(t) / (d["lines"] / 1e6) if d["lines"] else 0.0
                per.append(p)
                cells.append("%26s" % ("%.2f, %.3f" % (ms(t), p)))
            ratio = per[2] / per[0] if per[0] > 0 else float("nan")
            kind = "same" if 0.85 <= ratio <= 1.15 else ("grows" if ratio > 1.15 else "shrinks")
            cost.append("%-34s%s%9.2f %s" % (l[:34], "".join(cells), ratio, kind))
        cells = []
        for g in GS:
            d = data[(scene, g)]
            reads = sorted(r[2] for r in d["runs"])
            cells.append("%26s" % ("%.1f, %.3f" % (reads[len(reads) // 2] * 1e3, reads[len(reads) // 2] * 1e3 / (d["lines"] / 1e6))))
        cost += ["%-34s%s" % ("the whole read (host's ms)", "".join(cells)), ""]
    open(out_dir + "/cost_per_line.txt", "w").write("\n".join(cost) + "\n")
    # per scene and g files
    for scene in SCENES:
        for g in GS:
            d = data[(scene, g)]
            samp = d.get("samp")
            lines = S.write_kernels(root, out_dir, "g%d" % g, "g%d" % g, "g4" if g == 4 else "none", scene, d["run"], d["fr"], (d["first"], d["last"]), samp)
            open("%s/kernels_%s_g%d.txt" % (out_dir, scene, g), "w").write("\n".join(lines) + "\n")
            if g == 4:
                tl = S.write_timeline(d["run"], d["pre"], d["fr"], (d["first"], d["last"]))
                open("%s/timeline_%s_g4.txt" % (out_dir, scene), "w").write("\n".join(tl) + "\n")
                nl = S.write_ncu(root, "g4", scene, "g4")
                if nl:
                    open("%s/ncu_%s_g4.txt" % (out_dir, scene), "w").write("\n".join(nl) + "\n")
            # steps
            cpath = "%s/census/%s_g%d.log" % (root, scene, g)
            steps, readings = step_lines(cpath) if os.path.exists(cpath) else ([], [])
            clog = open(cpath).read() if os.path.exists(cpath) else ""
            layout = re.search(r"direct layout: .*? a batch of (\d+) events", clog)
            batch = int(layout.group(1)) if layout else 0
            run = d["run"]
            fr = d["fr"]
            per_step = []
            cur = None
            for k in fr:
                if k["fn"] == "take_kernel":
                    cur = [0, 0, 0]
                    per_step.append(cur)
                if cur is not None:
                    cur[0] += 1
                    if k["dur"] / 1e3 < SHORT_US:
                        cur[1] += 1
                    cur[2] += k["dur"]
            sl = ["Steps and readings of %s, Ray g = %d (census build for the steps and readings; the trace for the launches)." % (scene, g), "",
                  "slots in a batch: %d (the frame's memory budget decides it: half of 2048 MB for the lines' buffers over the bytes a slot holds, a slot holding its share of the pool of fan x batch paths)" % batch,
                  "steps: %d; readings: %d" % (len(steps), len(readings)),
                  "lines a step takes (paths from the pool + the camera's): %s" % quantiles([s[1] for s in steps]),
                  "  of them the camera's: %s" % quantiles([s[2] for s in steps]),
                  "steps that take fewer than half a batch: %d of %d; steps that take nothing: %d" % (sum(1 for s in steps if s[1] * 2 < batch), len(steps), sum(1 for s in steps if s[1] == 0)),
                  "slots filled after a step: %s" % quantiles([s[3] for s in steps]),
                  "slots a reading reads: %s (of %d)" % (quantiles(readings), batch),
                  "paths in the pool after a step: %s; at most %d" % (quantiles([s[4] for s in steps]), max([s[4] for s in steps] or [0])),
                  "lattice lines owed after a step: %s" % quantiles([s[5] for s in steps]),
                  "launches a step (from the trace, take_kernel to take_kernel): %s; launches under %.0f us (nothing to do): %d of %d, %.1f %% of the launches" % (
                      quantiles([p[0] for p in per_step]), SHORT_US, sum(p[1] for p in per_step), sum(p[0] for p in per_step), 100.0 * sum(p[1] for p in per_step) / max(1, sum(p[0] for p in per_step))), "",
                  "%6s %8s %8s %8s %9s %9s" % ("step", "took", "camera", "filled", "pool", "owed")]
            for s in steps[:40]:
                sl.append("%6d %8d %8d %8d %9d %9d" % (s[0], s[1], s[2], s[3], s[4], s[5]))
            if len(steps) > 40:
                sl.append("   ... (%d steps more: see the quartiles above)" % (len(steps) - 40))
            open("%s/steps_%s_g%d.txt" % (out_dir, scene, g), "w").write("\n".join(sl) + "\n")
            # census
            cs = census_lines(cpath) if os.path.exists(cpath) else {}
            if cs:
                tl_lines = sum(v[0] for v in cs.values())
                tl_events = sum(v[1] for v in cs.values())
                tl_light = sum(v[6] for v in cs.values())
                tl_neg = sum(v[7] for v in cs.values())
                rows = ["The lines of the frame by what they are (Ray g = %d, %s; every filled slot counted at its reading). Depth = the events the line's path had before it." % (g, scene),
                        "camera lines: the first line of each pixel; lattice lines: the g x g lines of a camera event, and what goes on after them; sharp branches: what the camera's events of mirrors and glass let go on.",
                        "events: lines whose answer is an event (what the read kernels work on); ended: ended by a surface or a budget; empty: left the scene; shell: stopped by the shell rule.",
                        "light = sum over the lines of share x weight x value + the lamp connections' and shell's terms, the three channels added; throughput = the mean of share x the largest weight.", "",
                        "%-48s %10s %6s | %10s %6s | %9s %9s %9s | %10s %7s %8s | %10s" % ("class", "lines", "%", "events", "%", "ended", "empty", "shell", "light", "%", "per line", "throughput")]
                for k, name in enumerate(CLASSES):
                    v = cs.get(k)
                    if not v or v[0] == 0:
                        continue
                    rows.append("%-48s %10d %5.1f%% | %10d %5.1f%% | %9d %9d %9d | %10.1f %6.2f%% %8.4f | %10.4f" % (name, v[0], 100.0 * v[0] / tl_lines, v[1], 100.0 * v[1] / max(1, tl_events), v[2], v[3], v[4], v[6],
                                                                                                                100.0 * v[6] / max(1e-9, tl_light), v[6] / v[0], v[8] / v[0]))
                rows.append("%-48s %10d %6s | %10d %6s | %29s | %10.1f (negative parts %.1f)" % ("all", tl_lines, "", tl_events, "", "", tl_light, tl_neg))
                deep = [cs.get(k) for k in (4, 5, 9, 10) if cs.get(k)]
                dl = sum(v[0] for v in deep)
                rows.append("")
                rows.append("depth 5 and more (both kinds): %d lines = %.1f %% of the lines, %.1f %% of the events, %.2f %% of the light" % (dl, 100.0 * dl / tl_lines, 100.0 * sum(v[1] for v in deep) / max(1, tl_events),
                                                                                                                                   100.0 * sum(v[6] for v in deep) / max(1e-9, tl_light)))
                open("%s/census_%s_g%d.txt" % (out_dir, scene, g), "w").write("\n".join(rows) + "\n")
    print("wrote", out_dir)


main()
