#!/usr/bin/env python3
"""profile_summary.py ROOT: from the records of the profile (ROOT/A_flight_r1, B_flight_r4, C_ray_r1, D_clipped: the tables of run_round.py and their nsys exports; ROOT/sampler: the hardware
sampler's exports; ROOT/ncu: the ncu runs; ROOT/memory: the traces with the memory of the device), the plain text tables of ROOT/summary: frame.txt, kernels_SCENE_READER.txt,
timeline_SCENE_READER.txt, ncu_SCENE_READER.txt, memory_SCENE_READER.txt. Run it where the records are."""
import bisect
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_lib as P  # noqa: E402

SETS = [("A", "A_flight_r1", "flight", "Flight, g = 1, reps = 1"), ("B", "B_flight_r4", "flight_reps4", "Flight, g = 1, reps = 4"), ("C", "C_ray_r1", "ray", "Ray, g = 1, shell = 1, reps = 1"),
        ("D", "D_clipped", "flight", "Flight, g = 1, reps = 1, the clipped scenes")]
SIX = ["two_lamps", "blog_mirror", "blog_spheres", "reading_room", "workshop", "arcade"]
CLIPPED = ["big_lamp", "enclosure", "two_boxes"]
WANT = ("GR Active [Throughput %]", "SMs Active [Throughput %]", "SM Issue [Throughput %]", "Compute Warps in Flight [Throughput %]", "Unallocated Warps in Active SMs [Throughput %]",
        "DRAM Read Bandwidth [Throughput %]", "DRAM Write Bandwidth [Throughput %]")
SHORT = ("GR active", "SMs active", "SM issue", "warps in flight", "unallocated warps", "DRAM read", "DRAM write")
STAGE_RE = re.compile(r"^(\S[^\n]*?)\s{2,}(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)$", re.M)


def ms(ns):
    return ns / 1e6


def read_logs(folder, scene):
    runs = []
    for i in (1, 2, 3):
        p = "%s/%s_run%d.log" % (folder, scene, i)
        if os.path.exists(p):
            m = re.search(r"wall: loading ([\d.]+) s, preparation ([\d.]+) s, the read ([\d.]+) s", open(p).read())
            if m:
                runs.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    stages, held = [], None
    p = "%s/%s_profile.log" % (folder, scene)
    if os.path.exists(p):
        text = open(p).read()
        for m in STAGE_RE.finditer(text):
            stages.append((m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(5))))
        h = re.search(r"the device held at most ([\d.]+)", text)
        held = float(h.group(1)) if h else None
        lines = re.search(r"lines a pixel ([\d.]+)", text)
    return runs, stages, held


def sample_frame(path, kernels, window, excl=None):
    """The sampler's means over the frame's window and by kernel; None where there is no record."""
    if not os.path.exists(path):
        return None
    s = P.sampler(path)
    if s is None:
        return None
    names, rows, times = s
    want = [n for n in WANT if n in names.values()]
    a, b = window
    starts = [k["start"] for k in kernels]
    total = {w: 0.0 for w in want}
    n = 0
    per = {}
    for t in times[bisect.bisect_left(times, a):bisect.bisect_right(times, b)]:
        if excl and excl[0] <= t <= excl[1]:
            continue
        r = rows[t]
        n += 1
        i = bisect.bisect_right(starts, t - 10000) - 1
        label = kernels[i]["label"] if i >= 0 and kernels[i]["end"] >= t - 10000 else "(no kernel)"
        p = per.setdefault(label, [0, {w: 0.0 for w in want}])
        p[0] += 1
        for w in want:
            v = r.get(w, 0.0)
            total[w] += v
            p[1][w] += v
    if n == 0:
        return None
    return {"n": n, "mean": {w: total[w] / n for w in want}, "per": per, "idle": per.get("(no kernel)", [0])[0] / n, "want": want}


def ncu_values(path):
    rows = list(csv.reader(open(path)))
    if len(rows) < 3:
        return None
    h = rows[0]
    v = rows[2] if len(rows) > 2 else rows[-1]
    d = {}
    for a, b in zip(h, v):
        d[a] = b
    return d


def num(d, key, default=None):
    if key not in d:
        return default
    s = d[key].replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return default


def ncu_block(d):
    """The lines of one ncu measurement, plain."""
    g = lambda k: num(d, k)
    out = []
    dur = g("gpu__time_duration.sum")
    out.append("duration %.1f us" % (dur / 1e3) if dur is not None else "duration ?")
    out.append("grid %d x block %d = %d threads; waves per SM %.2f" % (g("launch__grid_size") or 0, g("launch__block_size") or 0, g("launch__thread_count") or 0, g("launch__waves_per_multiprocessor") or 0))
    out.append("lanes at work per instruction (of 32): %.2f" % (g("smsp__thread_inst_executed_per_inst_executed.ratio") or 0))
    out.append("instructions per cycle per SM: %.2f; issue slots used: %.1f %%; SM active cycles: %.1f %%" % (g("sm__inst_executed.avg.per_cycle_active") or 0,
                                                                                                      g("smsp__issue_active.avg.pct_of_peak_sustained_active") or 0,
                                                                                                      g("sm__cycles_active.avg.pct_of_peak_sustained_elapsed") or 0))
    out.append("registers per thread %d; stack %d bytes; shared memory per block %d bytes" % (g("launch__registers_per_thread") or 0, g("launch__stack_size") or 0, g("launch__shared_mem_per_block") or 0))
    if (g("launch__occupancy_limit_registers") or 0) > 0:
        out.append("blocks per SM allowed by: registers %d, shared memory %d, warps %d, block slots %d" % (g("launch__occupancy_limit_registers") or 0, g("launch__occupancy_limit_shared_mem") or 0,
                                                                                                     g("launch__occupancy_limit_warps") or 0, g("launch__occupancy_limit_blocks") or 0))
        out.append("occupancy: theoretical %.1f %%, achieved %.1f %%" % (g("sm__maximum_warps_per_active_cycle_pct") or 0, g("sm__warps_active.avg.pct_of_peak_sustained_active") or 0))
    else:
        out.append("occupancy: the card's limits are not reported for an OptiX launch; achieved %.1f %% of the warp slots (the grid is %d blocks on %d SMs)" % (g("sm__warps_active.avg.pct_of_peak_sustained_active") or 0, g("launch__grid_size") or 0, 82))
    out.append("L1 hit rate %.1f %%; L2 hit rate %.1f %%; DRAM read %.2f MB, written %.2f MB; DRAM throughput %.1f %% of peak" % (
        g("l1tex__t_sector_hit_rate.pct") or 0, g("lts__t_sector_hit_rate.pct") or 0, (g("dram__bytes_read.sum") or 0) / 1e6, (g("dram__bytes_write.sum") or 0) / 1e6,
        g("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed") or 0))
    out.append("local memory: %.2f M sectors loaded, %.2f M stored (instructions: %.2f M loads, %.2f M stores); global load instructions %.2f M" % (
        (g("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum") or 0) / 1e6, (g("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum") or 0) / 1e6,
        (g("smsp__inst_executed_op_local_ld.sum") or 0) / 1e6, (g("smsp__inst_executed_op_local_st.sum") or 0) / 1e6, (g("smsp__inst_executed_op_global_ld.sum") or 0) / 1e6))
    stalls = []
    for k in d:
        m = re.match(r"smsp__average_warps_issue_stalled_(.*)_per_issue_active\.ratio", k)
        if m and num(d, k) is not None:
            stalls.append((num(d, k), m.group(1)))
    stalls.sort(reverse=True)
    out.append("stalls (warp cycles per issued instruction, largest first): " + ", ".join("%s %.2f" % (n.replace("_", " "), v) for v, n in stalls if v >= 0.005))
    return out, stalls, dur


def ncu_short(d):
    out, stalls, dur = ncu_block(d)
    g = lambda k: num(d, k) or 0
    top = ", ".join("%s %.1f" % (n.replace("_", " "), v) for v, n in stalls[:3])
    theo = g("sm__maximum_warps_per_active_cycle_pct")
    return "ncu: %.1f us, lanes %.1f of 32, IPC %.2f, occupancy %.0f %% (possible: %s), %d regs, top stalls: %s" % (
        (dur or 0) / 1e3, g("smsp__thread_inst_executed_per_inst_executed.ratio"), g("sm__inst_executed.avg.per_cycle_active"), g("sm__warps_active.avg.pct_of_peak_sustained_active"),
        ("%.0f %%" % theo) if theo > 0 else "not reported for OptiX", g("launch__registers_per_thread"), top)


def find_ncu(root, tag, scene, label):
    p = "%s/ncu/%s_%s__%s.csv" % (root, tag, scene, re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_"))
    return ncu_values(p) if os.path.exists(p) else None


def write_kernels(root, out, setkey, folder, tag, scene, run, frame, window, samp, excl=0):
    first, last = window
    last = last - excl
    total_kernel = sum(k["dur"] for k in frame)
    groups = {}
    for k in frame:
        groups.setdefault(k["label"], []).append(k)
    lines = []
    lines.append("Every kernel of the frame of %s, %s. Frame = %.3f ms (the read's first step to the last launch); the kernels' own time added = %.3f ms." % (scene, setkey, ms(last - first), ms(total_kernel)))
    lines.append("share of frame = the launches' time added over the frame's length (launches that overlap each other can make the sum pass 100 %); share of kernel time = over the added time of all launches.")
    if samp:
        lines.append("The sampler columns come from a separate run under the hardware sampler: the samples that fell in the kernel's launches (a percent of the card's peak; the share is of the frame's samples).")
    lines.append("")
    head = "%-34s %8s %10s %10s %9s %9s %12s" % ("kernel", "launches", "total ms", "longest ms", "% frame", "% kernel", "threads(max)")
    if samp:
        head += " %7s %9s %9s %9s %9s %9s" % ("samples%", "SMs act", "SM issue", "warps", "DRAM rd", "DRAM wr")
    lines.append(head)
    ncu_lines = []
    for label, ks in sorted(groups.items(), key=lambda g: -sum(k["dur"] for k in g[1])):
        t = sum(k["dur"] for k in ks)
        row = "%-34s %8d %10.3f %10.3f %8.1f%% %8.1f%% %12d" % (label[:34], len(ks), ms(t), ms(max(k["dur"] for k in ks)), 100.0 * t / (last - first), 100.0 * t / total_kernel, max(k["threads"] for k in ks))
        if samp:
            p = samp["per"].get(label)
            if p:
                c, q = p
                w = samp["want"]
                get = lambda name: q[name] / c if name in q else 0.0
                row += " %6.1f%% %9.1f %9.1f %9.1f %9.1f %9.1f" % (100.0 * c / samp["n"], get(WANT[1]), get(WANT[2]), get(WANT[3]), get(WANT[5]), get(WANT[6]))
            else:
                row += " %7s" % "-"
        lines.append(row)
        d = find_ncu(root, tag, scene, label)
        if d is not None:
            ncu_lines.append("  " + label + ": " + ncu_short(d))
    lines.append("")
    lines.append("kernels with an ncu measurement of their largest launch (details in ncu_%s_%s.txt):" % (scene, setkey))
    lines.extend(ncu_lines if ncu_lines else ["  (none for this scene)"])
    return lines


def write_timeline(run, pre, frame, window, sgap=None):
    first, last = window
    events = []
    for k in frame:
        events.append((k["start"], 1, "%10.3f %9.3f  %-34s threads %-10d grid %-8s block %s" % (ms(k["start"] - first), ms(k["dur"]), k["label"][:34], k["threads"], "-" if k["ray"] else k["grid"][0] * k["grid"][1] * k["grid"][2], "-" if k["ray"] else k["block"][0] * k["block"][1] * k["block"][2])))
    busy = P.merge([(k["start"], k["end"]) for k in frame])
    for i in range(len(busy) - 1):
        gap = busy[i + 1][0] - busy[i][1]
        if gap >= 20000:
            note = "  (the one-time start of the first OptiX launch under the tracer, not in the untraced read)" if sgap and busy[i][1] == sgap[0] else ""
            events.append((busy[i][1], 0, "%10.3f %9.3f  --- nothing runs on the card for %.3f ms%s" % (ms(busy[i][1] - first), ms(gap), ms(gap), note)))
    for s, e, name in run.waits:
        if s >= first and s <= last and e - s >= 20000:
            events.append((s, 2, "%10.3f %9.3f  >>> the host waits in %s" % (ms(s - first), ms(e - s), name.split("_v")[0])))
    for s, e, kind, nbytes in run.copies:
        if s >= first and s <= last and kind == "copy" and e - s >= 20000:
            events.append((s, 3, "%10.3f %9.3f  >>> copy of %d bytes" % (ms(s - first), ms(e - s), nbytes)))
    events.sort()
    lines = ["Every launch of the frame in order. Columns: start (ms from the frame's first launch), duration (ms), kernel, threads (for a raygen: the launch width, one thread a ray), grid size (blocks), block size.",
             "'---' lines: nothing runs on the card for at least 0.02 ms; '>>>' lines: a call of the host that waits (synchronise, copy to the host) of at least 0.02 ms.",
             "The %d launches before the frame (the preparation: the structures, distance levels, buffers, first hits and camera list) are not listed; they end %.3f ms before the frame's first launch." % (len(pre), ms(first - max(k["end"] for k in pre))) if pre else "",
             "", "%10s %9s  %s" % ("start ms", "ms", "what")]
    lines.extend(e[2] for e in events)
    return lines


def merged_waits(run, window):
    first, last = window
    agg = {}
    for s, e, name in run.waits:
        if s >= first and s <= last:
            n = name.split("_v")[0]
            c, t = agg.get(n, (0, 0))
            agg[n] = (c + 1, t + (e - s))
    return agg


def memory_rows(root, scene, reader_tag):
    path = "%s/memory/%s_%s.sqlite" % (root, reader_tag, scene)
    if not os.path.exists(path):
        return None, None
    import sqlite3
    db = sqlite3.connect(path)
    try:
        rows = db.execute("select start, bytes, memKind, memoryOperationType from CUDA_GPU_MEMORY_USAGE_EVENTS where memKind in (1, 2) order by start").fetchall()
    except sqlite3.Error:
        return None, None
    run = P.Run(path)
    pre, fr = run.frame()
    return rows, (fr[0]["start"], fr[-1]["end"])


def write_ncu(root, tag, scene, rtag):
    if tag is None or not os.path.isdir(root + "/ncu"):
        return None
    jobs = [l for l in open(root + "/ncu/jobs.txt")] if os.path.exists(root + "/ncu/jobs.txt") else []
    out = ["ncu (Nsight Compute) of the largest launch of every kernel that takes 2 % or more of the frame's kernel time in this scene, and of each raygen of OptiX; one launch each, measured alone",
           "(one launch alone on the card, the card's clocks not locked, its caches flushed before the launch, so a duration here is near the trace's and a little longer where the launch would find warm caches in the frame). The launch is the one the trace shows longest.", ""]
    n = 0
    for line in jobs:
        f = line.split()
        if f[0] != tag or f[1] != scene:
            continue
        m = re.match(r"\S+ \S+ (.*?) share +([\d.]+) % launches +(\d+) largest ([\d.]+) ms", line)
        label = m.group(1).strip()
        d = find_ncu(root, tag, scene, label)
        out.append("%s: %s %% of the frame's kernel time over %s launches; the largest launch %s ms in the trace" % (label, m.group(2), m.group(3), m.group(4)))
        if d is None:
            out.append("    (no measurement)")
        else:
            n += 1
            out.extend("    " + l for l in ncu_block(d)[0])
        out.append("")
    return out if n else None


def write_memory(root, tag, scene):
    if tag is None:
        return None
    rows, window = memory_rows(root, scene, tag)
    if rows is None:
        return None
    first, last = window
    out = ["The memory of the card over one run under the tracer (device memory and pinned host memory; CUDA's and OptiX's own and the program's). Times are ms from the frame's first launch",
           "(negative: before the frame, in loading and preparation). Allocations of 1 MiB or more are listed one by one; smaller ones are counted. 'device total' is the sum of what is allocated.", "",
           "%10s %12s %10s  %-8s %s" % ("ms", "MB", "device MB", "memory", "event")]
    held = {1: 0, 2: 0}
    peak = 0
    small = {}
    inside = {"allocations": 0, "frees": 0, "allocated MB": 0.0}
    for start, nbytes, kind, op in rows:
        held[kind] += nbytes if op == 0 else -nbytes
        peak = max(peak, held[2])
        if first <= start <= last:
            inside["allocations" if op == 0 else "frees"] += 1
            inside["allocated MB"] += nbytes / 1048576.0 if op == 0 else 0
        if nbytes >= 1048576:
            out.append("%10.3f %12.3f %10.1f  %-8s %s" % ((start - first) / 1e6, nbytes / 1048576.0, held[2] / 1048576.0, "device" if kind == 2 else "pinned", "allocate" if op == 0 else "free"))
        else:
            small[(kind, op)] = small.get((kind, op), 0) + 1
    out.append("")
    out.append("allocations and frees of less than 1 MiB (count): " + ", ".join("%s %s %d" % ("device" if k == 2 else "pinned", "allocate" if o == 0 else "free", c) for (k, o), c in sorted(small.items())))
    out.append("largest device total over the run: %.1f MB" % (peak / 1048576.0))
    out.append("inside the frame (first launch to last launch): %d allocations (%.1f MB) and %d frees" % (inside["allocations"], inside["allocated MB"], inside["frees"]))
    return out


def main():
    root = sys.argv[1].rstrip("/")
    out_dir = root + "/summary"
    os.makedirs(out_dir, exist_ok=True)
    frame_lines = ["The profile of the read: one frame at 1920 x 1080 on one RTX 3090 (a whole card, nothing else on it). Every number is from the records of this folder.",
                   "Times: 'read' is the host's wall time of the read (median of three runs without the profile); the trace's numbers are from a run under the tracer (a little slower).",
                   "Frame under the trace: the first step of the read (its first launch) to the last launch; the launches before it are the preparation (the structures, distance levels, buffers, first hits, camera list)."]
    stage_tables = []
    startup = []
    for setkey, folder, rtag, title in SETS:
        d = "%s/%s" % (root, folder)
        if not os.path.isdir(d):
            continue
        scenes = CLIPPED if setkey == "D" else SIX
        frame_lines += ["", "=" * 150, "%s: %s" % (setkey, title), "=" * 150, ""]
        frame_lines.append("%-13s %8s %8s %8s %8s %9s | %8s %9s %9s %9s %8s %8s %8s %6s | %s" % ("scene", "read ms", "run 1", "run 2", "run 3", "prep ms", "frame ms", "kernels", "no kernel", "no kernel", "launches", "gaps>.5", "gap ms", "waits", "sampler (frame means, % of peak)"))
        frame_lines.append("%-13s %8s %8s %8s %8s %9s | %8s %9s %9s %9s %8s %8s %8s %6s | %s" % ("", "", "", "", "", "", "", "busy ms", "ms", "% frame", "", "count", "largest", "ms", ""))
        stage_rows = {}
        order = []
        held_lines = []
        for scene in scenes:
            runs, stages, held = read_logs(d, scene)
            if not runs:
                continue
            reads = sorted(r[2] for r in runs)
            med = reads[len(reads) // 2]
            path = "%s/%s_nsys.sqlite" % (d, scene)
            line = "%-13s %8.1f %8s %8s %8s %9.0f |" % (scene, med * 1e3, *(["%.1f" % (r[2] * 1e3) for r in runs] + ["-"] * 3)[:3], sorted(r[1] for r in runs)[len(runs) // 2] * 1e3)
            if os.path.exists(path):
                run = P.Run(path)
                pre, fr = run.frame()
                first, last, busy, gaps = P.busy_and_gaps(fr)
                sgap = None
                excl = (sgap[1] - sgap[0]) if sgap else 0
                length = last - first - excl
                busy_ns = sum(b - a for a, b in busy)
                big = [g for g in gaps if g[1] - g[0] > 5e5 and not (sgap and g[0] == sgap[0])]
                waits = merged_waits(run, (first, last))
                wt = sum(t for c, t in waits.items() if False) if False else sum(t for c, t in waits.values())
                tag = setkey
                samp = None
                ssum = "(none)"
                spath = "%s/sampler/%s_%s.sqlite" % (root, tag, scene)
                if os.path.exists(spath):
                    srun = P.Run(spath)  # the sampler's own run has its own frame
                    spre, sfr = srun.frame()
                    sf, sl, sb, sg = P.busy_and_gaps(sfr)
                    sgap2 = None
                    sexcl = (sgap2[1] - sgap2[0]) if sgap2 else 0
                    samp = sample_frame(spath, sfr, (sf, sl), sgap2)
                    if samp:
                        sidle = 100.0 * (1.0 - sum(b - a for a, b in sb) / (sl - sf - sexcl))
                        ssum = "no kernel %.1f %% | " % sidle + " | ".join("%s %.1f" % (SHORT[WANT.index(w)], samp["mean"][w]) for w in samp["want"])
                line += " %8.1f %9.1f %9.1f %8.1f%% %8d %8d %8.2f %6.1f | %s" % (ms(length), ms(busy_ns), ms(length - busy_ns), 100.0 * (length - busy_ns) / length, len(fr), len(big),
                                                                                    ms(max((g[1] - g[0] for g in gaps if not (sgap and g[0] == sgap[0])), default=0)), ms(wt), ssum)
                if sgap:
                    startup.append("%s %s: %.1f ms" % (setkey, scene, ms(excl)))
                files = {}
                files["kernels_%s_%s.txt" % (scene, rtag)] = write_kernels(root, out_dir, rtag, folder, {"A": "flight", "C": "ray"}.get(setkey, "none"), scene, run, fr, (first, last), samp, excl)
                tl = write_timeline(run, pre, fr, (first, last), sgap)
                tl.append("")
                tl.append("The host's waiting calls in the frame (count, total ms): " + ", ".join("%s %d, %.3f" % (n, c, ms(t)) for n, (c, t) in sorted(waits.items(), key=lambda x: -x[1][1])))
                files["timeline_%s_%s.txt" % (scene, rtag)] = tl
                nl = write_ncu(root, {"A": "flight", "C": "ray"}.get(setkey), scene, rtag)
                if nl:
                    files["ncu_%s_%s.txt" % (scene, rtag)] = nl
                ml = write_memory(root, {"A": "flight", "C": "ray"}.get(setkey), scene)
                if ml:
                    files["memory_%s_%s.txt" % (scene, rtag)] = ml
                for name, lines in files.items():
                    with open("%s/%s" % (out_dir, name), "w") as f:
                        f.write("\n".join(lines) + "\n")
            frame_lines.append(line)
            for name, n, items, t in stages:
                if name not in stage_rows:
                    order.append(name)
                    stage_rows[name] = {}
                stage_rows[name][scene] = (n, t)
            if held is not None:
                held_lines.append("%s %.0f MB" % (scene, held))
        frame_lines.append("")
        frame_lines.append("Largest device memory held (profile run): " + ", ".join(held_lines))
        frame_lines.append("")
        frame_lines.append("Stages of the read (ms, the profile run: each stage is waited for, so they add to a little more than the read); calls in brackets:")
        frame_lines.append("%-42s" % "stage" + "".join("%16s" % s for s in scenes))
        for name in order:
            if all(stage_rows[name].get(s, (0, 0.0))[1] < 0.05 for s in scenes):
                continue
            frame_lines.append("%-42s" % name[:42] + "".join("%16s" % ("%.2f (%d)" % (stage_rows[name][s][1], stage_rows[name][s][0]) if s in stage_rows[name] else "-") for s in scenes))
    with open(out_dir + "/frame.txt", "w") as f:
        f.write("\n".join(frame_lines) + "\n")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
