#!/usr/bin/env python3
"""ncu_table.py FILE...: the numbers of single-launch Nsight Compute text reports (out/prof/ncu/*.txt), one line a file."""
import re
import sys


def pick(text, label, group=1):
    m = re.search(r"^\s+" + re.escape(label) + r"\s+\S*\s+([\d.,]+)\s*$", text, re.M)
    if not m:
        m = re.search(r"^\s+" + re.escape(label) + r"\s+([\d.,]+)\s*$", text, re.M)
    return float(m.group(group).replace(",", "")) if m else float("nan")


def launches(paths):
    """(name, text) of each profiled launch of the files (a file of several launches is split at the kernels' header lines)."""
    for path in paths:
        whole = open(path).read()
        header = re.compile(r"^\s+\S[^\n]*?\(\d+, \d+, \d+\)x\(\d+, \d+, \d+\)", re.M)
        starts = [m.start() for m in header.finditer(whole)]
        name = path.split("/")[-1]
        if len(starts) <= 1:
            yield name, whole
            continue
        for n, start in enumerate(starts):
            yield "%s #%d" % (name, n + 1), whole[start:starts[n + 1] if n + 1 < len(starts) else len(whole)]


def main():
    print("%-30s %-34s %9s %5s %5s %5s %6s %5s %5s %5s %6s %5s  %s" % ("report", "kernel (grid)", "duration", "issue", "act/w", "occ%", "theor", "regs", "L1%", "L2%", "DRAM%", "waste", "largest stall"))
    for path, text in launches(sys.argv[1:]):
        k = re.search(r"^\s+(\S[^\n]*?)\s+\((\d+), (\d+), (\d+)\)x\((\d+), \d+, \d+\)", text, re.M)
        if not k:
            print("%-30s no kernel profiled" % path.split("/")[-1])
            continue
        kname = re.sub(r"\(.*", "", k.group(1)).split("::")[-1][:22]
        grid = int(k.group(2)) * int(k.group(3)) * int(k.group(4))
        dur = re.search(r"^\s+Duration\s+(\w+)\s+([\d.,]+)", text, re.M)
        micro = float(dur.group(2).replace(",", "")) * {"ms": 1000.0, "us": 1.0, "ns": 0.001, "s": 1e6}[dur.group(1)]
        waste = re.search(r"excessive sectors \((\d+)%", text)
        stall = re.search(r"spends ([\d.]+) cycles being stalled (?:waiting for|due to|on)? ?([^.]*?)\. .*?represents about ([\d.]+)% of", text, re.S)
        stall_text = "%s (%s %%)" % (re.sub(r"\s+", " ", stall.group(2))[:48], stall.group(3)) if stall else ""
        print("%-30s %-34s %7.1f us %5.2f %5.1f %5.1f %6.1f %5.0f %5.1f %5.1f %6.1f %5s  %s" % (
            path.replace(".txt", "")[:30], "%s (%d)" % (kname, grid), micro, pick(text, "Issued Warp Per Scheduler"), pick(text, "Avg. Active Threads Per Warp"),
            pick(text, "Achieved Occupancy"), pick(text, "Theoretical Occupancy"), pick(text, "Registers Per Thread", 1), pick(text, "L1/TEX Hit Rate"), pick(text, "L2 Hit Rate"),
            pick(text, "DRAM Throughput"), (waste.group(1) + "%") if waste else "-", stall_text))


main()
