#!/usr/bin/env python3
"""compare_average.py SCENE...: the mean of 64 repetitions of both programs (out/table/avg_SCENE_READER_s0.npy and _s64.npy: the device's two sets;
out/ref/SCENE_lookup_map_READER_g1_r64.npy: the CPU's). The difference of the device's set from the CPU's, smoothed over 9 x 9 pixels (rms and largest,
in percent of the picture's mean), against the difference of the device's two sets from each other: the noise the difference is judged by."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    a = np.load(path).astype(np.float32)
    return a.reshape(a.shape[0], a.shape[1], -1).mean(axis=2)


def box_mean(x, k=9):
    pad = k // 2
    p = np.pad(x, pad, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(p, axis=0, dtype=np.float32), axis=1, dtype=np.float32), ((1, 0), (1, 0)))
    h, w = x.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / np.float32(k * k)


def main():
    for scene in sys.argv[1:]:
        for reader in ("ray", "flight"):
            try:
                a = load("%s/out/table/avg_%s_%s_s0.npy" % (ROOT, scene, reader))
                b = load("%s/out/table/avg_%s_%s_s64.npy" % (ROOT, scene, reader))
                c = load("%s/out/ref/%s_lookup_map_%s_g1_r64.npy" % (ROOT, scene, reader))
            except OSError as e:
                print("%-13s %-7s missing: %s" % (scene, reader, e))
                continue
            m = c.mean()
            parts = []
            for name, x, y in (("device-cpu", a, c), ("device64-cpu", b, c), ("device-device", a, b)):
                d = box_mean(x - y) / m
                parts.append("%s ratio %.5f rms %.3f %% max %.3f %%" % (name, x.mean() / y.mean(), 100 * np.sqrt((d ** 2).mean()), 100 * np.abs(d).max()))
            print("%-13s %-7s %s" % (scene, reader, "; ".join(parts)))


main()
