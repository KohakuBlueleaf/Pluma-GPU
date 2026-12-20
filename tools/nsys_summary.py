#!/usr/bin/env python3
"""nsys_summary.py REPORT.sqlite: from an Nsight Systems export, the read's GPU window (the first kernel to the last), the share of it in which a kernel runs,
the gaps and the host's CUDA calls inside them (count, time), and the ten kernels with the largest sums. Numbers only. `summarize` gives the same as a dict."""
import bisect
import sqlite3
import sys

SYNC_CALLS = ("cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize", "cudaMemcpy", "cuStreamSynchronize", "cuMemcpyDtoH", "cuMemcpyDtoHAsync")


def merge(spans):
    spans = sorted(spans)
    out = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def summarize(path):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    kernels = db.execute("select start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    first = min(k[0] for k in kernels)
    last = max(k[1] for k in kernels)
    busy = merge([(k[0], k[1]) for k in kernels])
    busy_ns = sum(b - a for a, b in busy)
    gaps = [(busy[i][1], busy[i + 1][0]) for i in range(len(busy) - 1)]
    r = {"window": (last - first) / 1e9, "busy": busy_ns / 1e9, "share": 100.0 * busy_ns / (last - first), "launches": len(kernels), "gaps": len(gaps),
         "gap_time": sum(b - a for a, b in gaps) / 1e9, "gaps_1ms": sum(1 for g in gaps if g[1] - g[0] > 1e6),
         "gaps_1ms_time": sum(b - a for a, b in gaps if b - a > 1e6) / 1e9, "gap_largest": max((b - a for a, b in gaps), default=0) / 1e9}
    calls = db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where end > ? and start < ?", (first, last)).fetchall()
    starts = [g[0] for g in gaps]
    by_name = {}
    for s, e, n in calls:
        name = names.get(n, str(n)).split("_v")[0]
        count, total, inside = by_name.get(name, (0, 0, 0))
        overlap = 0
        i = max(0, bisect.bisect_right(starts, e) - 1)
        while i >= 0 and gaps[i][1] > s:
            overlap += max(0, min(e, gaps[i][1]) - max(s, gaps[i][0]))
            i -= 1
        by_name[name] = (count + 1, total + (e - s), inside + overlap)
    r["calls"] = by_name
    r["syncs"] = sum(c for n, (c, t, o) in by_name.items() if n in SYNC_CALLS)
    r["sync_time"] = sum(t for n, (c, t, o) in by_name.items() if n in SYNC_CALLS) / 1e9
    r["allocs"] = sum(by_name.get(n, (0, 0, 0))[0] for n in ("cudaMalloc", "cudaFree", "cudaMallocAsync", "cudaFreeAsync"))
    sums = {}
    for s, e, n in kernels:
        name = names.get(n, str(n))
        c, t, mx = sums.get(name, (0, 0, 0))
        sums[name] = (c + 1, t + (e - s), max(mx, e - s))
    r["kernels"] = sorted(sums.items(), key=lambda x: -x[1][1])
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        try:
            rows = db.execute("select start, end, bytes from %s where end > ? and start < ?" % table, (first, last)).fetchall()
            r[table] = (len(rows), sum(x[1] - x[0] for x in rows) / 1e9, sum(x[2] for x in rows) / 1048576.0, sum(1 for x in rows if x[2] < 65536))
        except sqlite3.Error:
            r[table] = (0, 0.0, 0.0, 0)
    return r


def main():
    r = summarize(sys.argv[1])
    print("GPU window (first kernel to last): %.3f s; a kernel runs for %.3f s of it (%.1f %%); %d kernel launches" % (r["window"], r["busy"], r["share"], r["launches"]))
    print("gaps: %d, together %.3f s; gaps above 1 ms: %d, together %.3f s; largest %.3f s" % (r["gaps"], r["gap_time"], r["gaps_1ms"], r["gaps_1ms_time"], r["gap_largest"]))
    print("host CUDA calls in the window (count, total time, time inside gaps):")
    for name, (c, t, o) in sorted(r["calls"].items(), key=lambda x: -x[1][2])[:12]:
        print("  %-34s %8d %10.3f s %10.3f s" % (name, c, t / 1e9, o / 1e9))
    print("synchronising calls: %d, %.3f s; allocations and frees: %d" % (r["syncs"], r["sync_time"], r["allocs"]))
    for table, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "copies"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memsets")):
        n, t, mb, small = r[table]
        print("%s in the window: %d, %.3f s, %.1f MB; below 64 KB: %d" % (label, n, t, mb, small))
    busy = r["busy"] * 1e9
    print("the ten kernels with the largest sums (launches, sum s, share of the busy time, largest launch s):")
    for name, (c, t, mx) in r["kernels"][:10]:
        print("  %-70s %7d %9.3f %6.1f %% %9.3f" % (name[:70], c, t / 1e9, 100.0 * t / busy, mx / 1e9))


if __name__ == "__main__":
    main()
