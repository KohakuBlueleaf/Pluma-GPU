#!/usr/bin/env python3
"""direct_faults.py SCENE: the events whose direct term differs from the CPU's (out/fe2/SCENE.dd against out/table/SCENE.gd), by cell, piece and side.
usage: direct_faults.py SCENE [GD] [LIMIT]"""
import collections
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("cd", "tools/compare_direct.py")
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)
FE = np.dtype([("kind", "i4"), ("cell", "i4"), ("piece", "i4"), ("side", "i4"), ("dist", "f4"), ("pt", "f4", 3), ("passes", "i4"), ("face", "i4")])


def main():
    scene = sys.argv[1]
    gd = sys.argv[2] if len(sys.argv) > 2 else "out/table/%s.gd" % scene
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-2
    cpu = cd.load("out/fe2/%s.dd" % scene, cd.CPU)
    gpu = cd.load(gd, cd.GPU)
    fe = np.fromfile("out/table/%s.fe" % scene, dtype=FE, offset=8)
    index = {int(k): i for i, k in enumerate(cpu["key"])}
    rows = np.array([index.get(int(k), -1) for k in gpu["key"]])
    ok = (gpu["reason"] == 0) & (rows >= 0) & (gpu["pending"] == 0) & (gpu["over"] == 0)
    a = gpu["mapped"]
    b = np.zeros_like(a)
    b[rows >= 0] = cpu["mapped"][rows[rows >= 0]] + cpu["connected"][rows[rows >= 0]]
    scale = np.maximum(np.abs(b).max(1), 1e-4)
    bad = ok & (np.abs(a - b).max(1) > limit * scale + 1e-5)
    print("events %d, bad %d (limit %g)" % (ok.sum(), bad.sum(), limit))
    print(collections.Counter(zip(fe["cell"][bad].tolist(), fe["piece"][bad].tolist(), fe["side"][bad].tolist())).most_common(10))
    print("GPU sum of the bad %.4f, CPU %.4f" % (a[bad].sum(), b[bad].sum()))
    for i in np.nonzero(bad)[0][:6]:
        print("pixel %d,%d cell %d piece %d side %d GPU %s CPU %s" % (i % 480, i // 480, fe["cell"][i], fe["piece"][i], fe["side"][i], a[i], b[i]))


main()
