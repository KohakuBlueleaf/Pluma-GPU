#!/usr/bin/env python3
"""run_table.py [--device=N] [--scenes=a,b] [--readers=flight_g1_r1,...] [--stages=first,field,direct,pictures]: the one test of the GPU read.

For each scene of the six, against the CPU program's files (out/fe2/SCENE.{fe,fld,dd} and out/ref/SCENE_lookup_map_TAG.npy):
  first events (compare_first_events), the field part (compare_field, the row alone), the direct term (compare_direct), then the final picture of
  each reader (flight g1 r1, g2 r1, g2 r4; ray g1 r1, g2 r1; field g1 r1) with, per item, the ratio of the means, the signed difference smoothed over
  a 9 x 9 box (its rms and its largest, in percent of the picture's mean) and the share of pixels above 1e-3 (the pixel-by-pixel comparison).
The table goes to out/table/table.txt; the GPU's logs and pictures are in out/table/.
"""
import argparse
import re
import subprocess
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = ["two_lamps", "blog_mirror", "blog_spheres", "reading_room", "workshop", "arcade"]
READERS = ["flight_g1_r1", "flight_g2_r1", "flight_g2_r4", "ray_g1_r1", "ray_g2_r1", "field_g1_r1"]


def run(cmd, log):
    t = time.time()
    with open(log, "w") as f:
        r = subprocess.run(cmd, shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t


def box_mean(x, k=9):
    pad = k // 2
    p = np.pad(x, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0, dtype=np.float32), axis=1, dtype=np.float32)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = x.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / np.float32(k * k)


def compare(a_path, b_path):
    a = np.load(a_path).astype(np.float32)
    b = np.load(b_path).astype(np.float32)
    a = a.reshape(a.shape[0], a.shape[1], -1)
    b = b.reshape(b.shape[0], b.shape[1], -1)
    mean_b = b.mean(dtype=np.float32)
    rel = (np.abs(a - b) / np.maximum(np.abs(b), np.float32(1e-3) * mean_b)).max(axis=2)
    d = box_mean((a - b).mean(axis=2)) / mean_b
    return {"ratio": float(a.mean(dtype=np.float32) / mean_b), "smooth_rms": float(100 * np.sqrt((d ** 2).mean())),
            "smooth_max": float(100 * np.abs(d).max()), "above": float(100 * np.count_nonzero(rel > 1e-3) / rel.size),
            "median": float(np.median(rel))}


def parse(text, pattern, default=None):
    m = re.search(pattern, text)
    return m.group(1) if m else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--readers", default=",".join(READERS))
    ap.add_argument("--table", default="out/table/table.txt")
    ap.add_argument("--stages", default="first,field,direct,pictures")
    ap.add_argument("--average-readers", default="ray,flight", help="the readers of the averaged sets (stage average)")
    ap.add_argument("--first-sample", default="0", help="the first repetition of the averaged sets (stage average)")
    args = ap.parse_args()
    stages = args.stages.split(",")
    rows = []
    gpu = "build/cuda/read_gpu out/fe2/%s.bcu 480 270 --preset=lowest --max-events=0 --device=" + args.device
    for scene in args.scenes.split(","):
        base = "out/table/" + scene
        if "first" in stages:
            code, sec = run(gpu % scene + " --reader=field --no-direct --first-events=%s.fe" % base, base + "_first.log")
            out = subprocess.run("python3 tools/compare_first_events.py out/fe2/%s.fe %s.fe" % (scene, base), shell=True, cwd=ROOT,
                                 capture_output=True, text=True).stdout
            rows.append((scene, "first events", "differing lines %s of %s" % (parse(out, r"any (\d+)", "?"), parse(out, r"^(\d+) lines", "?")),
                         code))
        if "field" in stages:
            code, sec = run(gpu % scene + " --reader=field --no-direct --picture=%s.pic" % base, base + "_field.log")
            out = subprocess.run("python3 tools/compare_field.py out/fe2/%s.fld %s.pic" % (scene, base), shell=True, cwd=ROOT,
                                 capture_output=True, text=True).stdout
            rows.append((scene, "field part", "ratio %s, above 1e-3 %s, smoothed %s" % (
                parse(out, r"ratio ([\d.]+)", "?"), parse(out, r"pixels above 1e-3: \d+ \(([\d.]+ %)\)", "?"),
                parse(out, r"smoothed \(9x9\) difference rms .* image mean .*: ([\d.]+ %)", "?")), code))
        if "direct" in stages:
            code, sec = run(gpu % scene + " --reader=ray --g=1 --direct=%s.gd" % base, base + "_direct.log")
            out = subprocess.run("python3 tools/compare_direct.py out/fe2/%s.dd %s.gd 480 270" % (scene, base), shell=True, cwd=ROOT,
                                 capture_output=True, text=True).stdout
            rows.append((scene, "direct term", "ratio %s, events above 1e-3 %s, all pairs done %s, pending %s, over capacity %s" % (
                parse(out, r"ratio ([\d.]+)", "?"), parse(out, r"events above 1e-3: \d+ \(([\d.]+ %)\)", "?"),
                parse(out, r"all pairs done (\d+)", "?"), parse(out, r"pending pair (\d+)", "?"), parse(out, r"over the capacity (\d+)", "?")), code))
        if "pictures" in stages:
            for reader in args.readers.split(","):
                name, g, r = reader.split("_")
                cmd = gpu % scene + " --reader=%s --g=%s --reps=%s --npy=%s_%s.npy" % (name, g[1:], r[1:], base, reader) + (" --shell=2" if name == "ray" else "")  # (the CPU's Ray is shell 2; the device's default is 1)
                code, sec = run(cmd, "%s_%s.log" % (base, reader))
                ref = "out/ref/%s_lookup_map_%s.npy" % (scene, reader)
                if code != 0:
                    rows.append((scene, reader, "the run ended with status %d (see %s_%s.log)" % (code, base, reader), code))
                    continue
                c = compare(ROOT + "/%s_%s.npy" % (base, reader), ROOT + "/" + ref)
                rows.append((scene, reader, "ratio %.5f, smoothed rms %.3f %% max %.3f %%, above 1e-3 %.3f %%, median %.1e, %.1f s" % (
                    c["ratio"], c["smooth_rms"], c["smooth_max"], c["above"], c["median"], sec), code))
    if "average" in stages:
        # The device's mean of 64 repetitions (g = 1, r = 64), kept for the averaged comparison with the CPU's (compare_average.py).
        for scene in args.scenes.split(","):
            for name in args.average_readers.split(","):
                out = "out/table/avg_%s_%s_s%s.npy" % (scene, name, args.first_sample)
                cmd = gpu % scene + " --reader=%s --g=1 --reps=64 --first-sample=%s --npy=%s" % (name, args.first_sample, out) + (" --shell=2" if name == "ray" else "")
                code, sec = run(cmd, out.replace(".npy", ".log"))
                rows.append((scene, "avg " + name + " s" + args.first_sample, "64 repetitions from %s, %.1f s" % (args.first_sample, sec), code))
    with open(ROOT + "/" + args.table, "w") as f:
        for scene, item, text, code in rows:
            line = "%-13s %-13s %s" % (scene, item, text)
            print(line)
            f.write(line + "\n")


main()
