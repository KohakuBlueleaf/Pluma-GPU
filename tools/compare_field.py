"""Compares the GPU's field picture with the CPU's (export_read --field-dump, read_gpu --picture).
usage: compare_field.py CPU.fld GPU.pic [OUT.png]
Pixels are compared where the GPU read the event (class 1, 2, 13 or 15) and the CPU took the look-up path only (path bit 1);
the means, the differences by relative error, and the smoothed difference (structure) are printed."""
import sys

import numpy as np

PIXEL = np.dtype([("mean", "f4", 3), ("path", "i4"), ("cell", "i4")])


def load(path):
    raw = open(path, "rb").read()
    w, h = (int(x) for x in np.frombuffer(raw[:8], np.int32))
    return w, h, np.frombuffer(raw[8:8 + w * h * PIXEL.itemsize], PIXEL).reshape(h, w)


def box(a, r):
    k = np.ones(2 * r + 1, np.float32) / (2 * r + 1)
    for axis in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, mode="valid"), axis, a)
    return a


def main():
    w, h, cpu = load(sys.argv[1])
    w2, h2, gpu = load(sys.argv[2])
    assert (w, h) == (w2, h2)
    klass = gpu["path"]
    print("GPU classes:", {int(k): int(n) for k, n in zip(*np.unique(klass, return_counts=True))})
    print("CPU path bits:", {int(k): int(n) for k, n in zip(*np.unique(cpu["path"], return_counts=True))})
    same_cell = cpu["cell"] == gpu["cell"]
    both = ((klass == 1) | (klass == 2) | (klass == 13) | (klass == 15)) & (cpu["path"] == 1)
    sky = (klass == 11) & (cpu["path"] == 0)
    both = both | sky
    print("pixels compared: %d of %d (the dump names another cell in %d: the first events are compared by compare_first_events.py)" % (both.sum(), w * h, (~same_cell).sum()))
    a, b = gpu["mean"][both], cpu["mean"][both]
    print("mean GPU %s  CPU %s  ratio %.6f" % (a.mean(0), b.mean(0), a.mean() / b.mean()))
    rel = np.abs(a - b).max(1) / np.maximum(np.abs(b).max(1), 1e-6)
    for q in (0.5, 0.9, 0.99, 0.999, 1.0):
        print("  relative difference, quantile %.3f: %.3e" % (q, np.quantile(rel, q)))
    print("  pixels above 1e-3: %d (%.4f %%)" % ((rel > 1e-3).sum(), 100.0 * (rel > 1e-3).sum() / rel.size))
    diff = np.where(both[..., None], gpu["mean"] - cpu["mean"], 0.0).astype(np.float32).mean(2)
    smooth = box(diff, 4)
    print("smoothed (9x9) difference rms %.3e of image mean %.3e: %.2f %%" % (np.sqrt((smooth ** 2).mean()), b.mean(),
                                                                          100 * np.sqrt((smooth ** 2).mean()) / b.mean()))
    if len(sys.argv) > 3:
        from PIL import Image
        scale = 4 * np.abs(diff).max() if np.abs(diff).max() > 0 else 1
        img = np.clip(0.5 + diff / scale * 0.5 * 8, 0, 1)
        Image.fromarray((img * 255).astype(np.uint8)).save(sys.argv[3])


main()
