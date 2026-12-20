#!/usr/bin/env python3
"""walk_counters.py LOG...: sums the "walk counters" and "walk histogram" lines of a run of the counting build (BCU_WALK_COUNTERS; one pair of lines a
call of the direct stage) and prints the means of a call of the walk and of a job of the receiver's own shadows. The largest of a call (max_*) is the
largest of all calls."""
import re
import sys


def read(path):
    totals, hists, fines, sums = {}, {}, {}, {}
    for line in open(path):
        if line.startswith("walk counters:"):
            for name, value in re.findall(r"(\w+)=(\d+)", line):
                value = int(value)
                if name in ("fx_spent_signed_share", "fx_spent_direct") and value >= 2**63:
                    value -= 2**64  # (a signed fixed-point sum is kept in two's complement)
                if name == "fx_spent_max_share":
                    name = "max_fx_spent_share"
                totals[name] = max(totals.get(name, 0), value) if name.startswith("max_") else totals.get(name, 0) + value
        m = re.match(r"walk histogram (.+?) \(0, 1, 2, 3-4, 5-8, \.\.\.\): (.*)", line)
        if m:
            counts = [int(v) for v in m.group(2).split()]
            old = hists.get(m.group(1), [0] * len(counts))
            hists[m.group(1)] = [a + b for a, b in zip(old, counts)]
        m = re.match(r"walk fine (.+?) \(0, then 4 a doubling from 1\): (.*)", line)
        if m:
            counts = [int(v) for v in m.group(2).split()]
            old = fines.get(m.group(1), [0] * len(counts))
            fines[m.group(1)] = [a + b for a, b in zip(old, counts)]
        m = re.match(r"walk fine sums (.+?): (.*)", line)
        if m:
            counts = [int(v) for v in m.group(2).split()]
            old = sums.get(m.group(1), [0] * len(counts))
            sums[m.group(1)] = [a + b for a, b in zip(old, counts)]
    return totals, hists, fines, sums


def percentile(counts, q):
    """The upper edge of the fine bucket that holds the q-th share of the jobs (bucket 0: below 1; bucket b: up to 2^(b/4))."""
    total = sum(counts)
    run = 0
    for b, c in enumerate(counts):
        run += c
        if run >= q * total:
            return 1.0 if b == 0 else 2.0 ** (b / 4.0)
    return 0.0


def main():
    for path in sys.argv[1:]:
        t, h, fine, sums = read(path)
        calls = max(t.get("calls", 0), 1)
        print(path)
        print("  walk calls %d (found an edge %.1f %%, usable %.1f %%)" % (t["calls"], 100.0 * t["found"] / calls, 100.0 * t["usable"] / calls))
        print("  a call of the tree walk reads: blocks %.1f (largest %d), cells %.1f (largest %d)" % (
            t["blocks"] / calls, t["max_blocks"], t["cells"] / calls, t["max_cells"]))
        windows = t.get("windows_16", 0) + t.get("windows_32", 0) + t.get("windows_64", 0)
        if windows:
            print("  bit windows (walks counted by their lanes' cells): 16 wide %d, 32 wide %d, 64 wide %d; footprints that left the window %d" % (
                t["windows_16"], t["windows_32"], t["windows_64"], t["windows_left"]))
        print("  rings the CPU's search goes through for the same answers %.2f a call, the walk's window %.2f" % (t["rings_cpu"] / calls, t["rings_walk"] / calls))
        print("  active lanes a step of the walk %.2f of 32 (%d steps)" % (t["lane_sum"] / max(t["lane_steps"], 1), t["lane_steps"]))
        jobs = max(t.get("tail_jobs", 0), 1)
        print("  receiver's own shadows: jobs %d, with a cone %.1f %%; strips %d (open at once %.1f %%, a cone covers %.1f %%), cut in halves %d times" % (
            t["tail_jobs"], 100.0 * t["tail_jobs_cones"] / jobs, t.get("strips", 0), 100.0 * t.get("strips_open", 0) / max(t.get("strips", 0), 1),
            100.0 * t.get("strips_one_cone_covers", 0) / max(t.get("strips", 0), 1), t.get("strip_splits", 0)))
        ends = t["tail_end_zero"] + t["tail_end_same"] + t["tail_end_between"] + t["tail_end_over"]
        print("  jobs end: share 0 %.1f %%, the map's share unchanged %.1f %%, in between %.1f %%, not read %.1f %% (of %d)" % (
            100.0 * t["tail_end_zero"] / max(ends, 1), 100.0 * t["tail_end_same"] / max(ends, 1), 100.0 * t["tail_end_between"] / max(ends, 1),
            100.0 * t["tail_end_over"] / max(ends, 1), ends))
        for name, counts in h.items():
            print("  %s (in the buckets 0, 1, 2, 3-4, 5-8, 9-16, ...): %s" % (name, " ".join(str(c) for c in counts[:12])))
        if t.get("cone_jobs_with", 0) or t.get("cone_jobs_without", 0):
            for kind in ("with", "without"):
                n = max(t["cone_jobs_" + kind], 1)
                print("  cell tree, jobs %s a cone (%d): nodes visited %.1f, triangles tested %.1f a job" % (kind, t["cone_jobs_" + kind], t["cone_nodes_" + kind] / n, t["cone_tested_" + kind] / n))
            print("  largest of all: %d nodes, %d triangles" % (t["max_cone_nodes"], t["max_cone_tested"]))
        for name, counts in fine.items():
            total = sum(counts)
            if name in sums and sum(sums[name]) > 0:
                heavy, run = 0, 0
                for b in range(len(counts) - 1, -1, -1):
                    take = min(counts[b], max(0, int(0.02 * total) - run))
                    heavy += sums[name][b] * take / counts[b] if counts[b] else 0
                    run += take
                print("  %s: the heaviest 2 %% of the items hold %.1f %% of the sum (%d items, sum %d)" % (name, 100.0 * heavy / sum(sums[name]), total, sum(sums[name])))
            print("  %s: %d; 50 %% %.0f, 90 %% %.0f, 99 %% %.0f, 99.9 %% %.0f" % (name, total, percentile(counts, 0.5), percentile(counts, 0.9), percentile(counts, 0.99),
                                                                                percentile(counts, 0.999)))
        kinds = [k for k in t if k.startswith("kind_")]
        if kinds and sum(t[k] for k in kinds):
            total = sum(t[k] for k in kinds)
            print("  steps of a lane of walk_kernel (%d, jobs taken %d): %s" % (total, t.get("kind_begin", 0), ", ".join("%s %.1f %%" % (k[5:], 100.0 * t[k] / total) for k in kinds if k != "kind_begin")))
        if t.get("steps_window", 0):
            all_steps = t["steps_window"] + t["steps_search"] + t["steps_share"]
            print("  steps a walk: mean %.1f (window's cut %.1f, edge search %.1f, share's sum %.1f), largest %d" % (
                all_steps / calls, t["steps_window"] / calls, t["steps_search"] / calls, t["steps_share"] / calls, t["max_steps"]))


main()
