#!/usr/bin/env python3
"""e2e_compare.py A B: two pictures of read_scene, given by the path without the extension (A.ppm, the 8-bit picture, and A.npy, the radiance).
One line, tab separated: share of identical 8-bit pixels (the three channels equal), share of identical 8-bit values, the largest 8-bit difference,
the PSNR of the 8-bit pictures (peak 255; 200 where equal), the relative MSE of the radiance (mean (a - b)^2 / (mean b)^2, b the second picture) and
the ratio of the means. Single precision."""
import sys
import numpy as np

F = np.float32

def ppm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"P6"
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), np.uint8).reshape(h, w, 3)

def main():
    a, b = sys.argv[1], sys.argv[2]
    pa, pb = ppm(a + ".ppm"), ppm(b + ".ppm")
    d = pa.astype(np.int16) - pb.astype(np.int16)
    mse = np.square(d.astype(F), dtype=F).mean(dtype=F)
    psnr = F(200) if mse == 0 else F(10) * np.log10(F(255 * 255) / mse)
    na, nb = np.load(a + ".npy").astype(F), np.load(b + ".npy").astype(F)
    mb = nb.mean(dtype=F)
    rel = np.square(na - nb, dtype=F).mean(dtype=F) / (mb * mb) if mb > 0 else F(np.inf)
    print("%.2f\t%.2f\t%d\t%.2f\t%.3e\t%.6f" % (100 * (np.abs(d).max(axis=2) == 0).mean(dtype=F), 100 * (d == 0).mean(dtype=F),
                                                 np.abs(d).max(), psnr, rel, na.mean(dtype=F) / mb))

main()
