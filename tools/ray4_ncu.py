#!/usr/bin/env python3
"""ray4_ncu.py ROOT [--run]: ncu of the largest launch of the five kernels that take most of the frame at g = 4 (Ray, shell 2) in reading_room and arcade, from the nsys records of ROOT/g4.
Plans ROOT/ncu/jobs.txt (the form profile_ncu.py writes) and with --run measures them (profiling build, a whole card)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_lib as P  # noqa: E402
import profile_ncu as N  # noqa: E402

SCENES = ["reading_room", "arcade"]
TOP = 5


def plan(root):
    jobs = []
    for scene in SCENES:
        path = "%s/nsysp/%s_nsys.sqlite" % (root, scene)  # (the trace of a profile run: each stage waited for, so the order of the launches is the same in every run)
        run = P.Run(path)
        _, frame = run.frame()
        total = sum(k["dur"] for k in frame)
        groups = {}
        for k in frame:
            groups.setdefault(k["label"], []).append(k)
        for label, ks in sorted(groups.items(), key=lambda g: -sum(k["dur"] for k in g[1]))[:TOP]:
            big = max(ks, key=lambda k: k["dur"])
            if big["ray"]:
                same = [k for k in run.kernels if k["ray"] == big["ray"]]
                mode, pattern = "nvtx", big["ray"] + "/"
            else:
                same = [k for k in run.kernels if k["fn"] == big["fn"]]
                mode, pattern = "name", big["fn"]
            skip = [k["corr"] for k in sorted(same, key=lambda k: k["corr"])].index(big["corr"])
            jobs.append({"tag": "g4", "scene": scene, "label": label, "share": 100.0 * sum(k["dur"] for k in ks) / total, "mode": mode, "pattern": pattern, "skip": skip,
                         "options": "--reader=ray --g=4 --profile", "grid": big["grid"][0], "block": big["block"][0], "dur": big["dur"], "launches": len(ks), "container": "out/fe4/%s.bcu" % scene})
    return jobs


def reduce_to_longest(path):
    """The csv of a window of launches (a header, the units, a row a launch): keeps the header, the units and the row of the longest launch."""
    import csv
    rows = list(csv.reader(open(path)))
    if len(rows) <= 3:
        return
    head = rows[0]
    at = head.index("gpu__time_duration.sum")
    data = rows[2:]
    best = max(data, key=lambda r: float(r[at].replace(",", "") or 0))
    with open(path, "w") as f:
        csv.writer(f).writerows([rows[0], rows[1], best])


def main():
    root = sys.argv[1]
    os.makedirs(root + "/ncu", exist_ok=True)
    N.BINARY = "build/nvtx4/read_gpu"
    jobs = plan(root)
    with open(root + "/ncu/jobs.txt", "w") as f:
        for j in jobs:
            f.write("%s %s %-30s share %5.1f %% launches %4d largest %.3f ms grid %d block %d: %s %s skip %d\n" % (j["tag"], j["scene"], j["label"], j["share"], j["launches"], j["dur"] / 1e6,
                                                                                                           j["grid"], j["block"], j["mode"], j["pattern"], j["skip"]))
    print("%d jobs" % len(jobs))
    if "--run" in sys.argv:
        for n, j in enumerate(jobs):
            j["skip"] = max(0, j["skip"] - 12)  # (the order of the launches is not the same in two runs: a window of launches is measured and the longest of them kept)
            N.COUNT = 24
            N.run_job(root, j)
            reduce_to_longest("%s/ncu/%s_%s__%s.csv" % (root, j["tag"], j["scene"], N.slug(j["label"])))
            print("done %d/%d %s %s" % (n + 1, len(jobs), j["scene"], j["label"]), flush=True)


main()
