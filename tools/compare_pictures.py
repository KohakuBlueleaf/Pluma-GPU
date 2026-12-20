#!/usr/bin/env python3
"""Compares two pictures (.npy of read_scene) of one scene: ratio of the means, the share of pixels whose relative
difference is above a limit, the largest differences, and a picture of the signed difference.

usage: compare_pictures.py A.npy B.npy [--limit L] [--png OUT.png]
The relative difference of a pixel is the largest over its channels of |a - b| / max(|b|, 1e-3 mean of b): a dark
pixel is not judged by its own small value. The png holds A, B and the signed difference (a - b) / mean(b) of the
pixel's channels (red where A is brighter, blue where it is darker, white is none, full colour at 20 percent of the
picture's mean), one beside the other, for looking at structure. Everything is single precision.
"""
import argparse

import numpy as np


def load(path):
    a = np.load(path).astype(np.float32)
    return a.reshape(a.shape[0], a.shape[1], -1)


def tone(x):
    return (255 * np.clip(x, 0, 1) ** np.float32(1 / 2.2)).astype(np.uint8)


def signed_picture(a, b, mean_b):
    d = (a.mean(axis=2) - b.mean(axis=2)) / mean_b / np.float32(0.2)
    d = np.clip(d, -1, 1)
    red = np.where(d > 0, 255, 255 * (1 + d))
    blue = np.where(d < 0, 255, 255 * (1 - d))
    green = 255 * (1 - np.abs(d))
    return np.stack([red, green, blue], axis=2).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--limit", type=float, default=1e-3)
    ap.add_argument("--png")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    if a.shape != b.shape:
        raise SystemExit("shapes differ: %s %s" % (a.shape, b.shape))
    mean_b = b.mean(dtype=np.float32)
    rel = (np.abs(a - b) / np.maximum(np.abs(b), np.float32(1e-3) * mean_b)).max(axis=2)
    ratio = a.mean(dtype=np.float32) / mean_b
    worst = np.argsort(rel, axis=None)[::-1][:2]
    where = ["(x=%d y=%d rel=%.2e a=%.4g b=%.4g)" % (
        i % rel.shape[1], i // rel.shape[1], rel.flat[i], a[i // rel.shape[1], i % rel.shape[1]].mean(dtype=np.float32),
        b[i // rel.shape[1], i % rel.shape[1]].mean(dtype=np.float32)) for i in worst]
    print("ratio of means %.6f | above %.0e: %.3f %% of %d | median %.1e 99th %.1e max %.2e | worst %s" % (
        ratio, args.limit, 100 * np.count_nonzero(rel > args.limit) / rel.size, rel.size, np.median(rel),
        np.percentile(rel, 99), rel.max(), " ".join(where)))
    if args.png:
        from PIL import Image
        scale = np.float32(0.5) / max(mean_b, np.float32(1e-6)) * np.float32(0.35)
        pa, pb = tone(a * scale), tone(b * scale)
        if pa.shape[2] == 1:
            pa, pb = np.repeat(pa, 3, axis=2), np.repeat(pb, 3, axis=2)
        Image.fromarray(np.concatenate([pa[:, :, :3], pb[:, :, :3], signed_picture(a, b, mean_b)], axis=1)).save(args.png)


main()
