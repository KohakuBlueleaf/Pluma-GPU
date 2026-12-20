"""Compares the GPU's direct term of the camera events with the CPU's (export_read --direct-dump, read_gpu --direct).
usage: compare_direct.py CPU.dd GPU.gd [WIDTH HEIGHT OUT.png]
The records are matched by the line's key. The CPU's record holds the light of the sources with no map (connections) and the maps' part;
this compares the maps' part (the pairs the GPU did) over the events whose pairs are all done. The events with a pair that needs a
look-up or a line, or that is not in the stage, are counted by reason, never compared."""
import sys

import numpy as np

CPU = np.dtype([("key", "u8"), ("connected", "f4", 3), ("mapped", "f4", 3), ("counts", "i8", 12)])
GPU = np.dtype([("key", "u8"), ("mapped", "f4", 3), ("done", "i4"), ("pending", "i4"), ("over", "i4"), ("reason", "i4"), ("work", "i4", 32)])
REASONS = {0: "in the stage", 1: "not an event", 2: "coated", 3: "rough with a narrow lobe or a branch", 4: "kernel zero (mirror, glass): nothing to add", 5: "an event of a reader's line that reads its row", 6: "an event of a ray-only line"}


def load(path, dtype):
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw[:8], np.int64)[0])
    return np.frombuffer(raw[8:8 + n * dtype.itemsize], dtype)


def main():
    cpu = load(sys.argv[1], CPU)
    gpu = load(sys.argv[2], GPU)
    index = {int(k): i for i, k in enumerate(cpu["key"])}
    n_gpu_events = int((gpu["reason"] != 1).sum())
    print("CPU records %d, GPU events %d" % (len(cpu), n_gpu_events))
    rows = np.array([index.get(int(k), -1) for k in gpu["key"]])
    event = gpu["reason"] != 1
    unmatched = event & (rows < 0)
    print("events with no CPU record (key not found): %d" % unmatched.sum())
    for r, name in REASONS.items():
        if r:
            print("  not in the stage, %s: %d" % (name, (gpu["reason"] == r).sum()))
    staged = event & (gpu["reason"] == 0) & (rows >= 0)
    clean = staged & (gpu["pending"] == 0) & (gpu["over"] == 0)
    print("in the stage %d: all pairs done %d, with a pending pair %d, over the capacity %d" %
          (staged.sum(), clean.sum(), (staged & (gpu["pending"] > 0)).sum(), (staged & (gpu["over"] > 0)).sum()))
    a = gpu["mapped"][clean]
    # The device's term holds the maps' part and the connections' (the sources with no map), the CPU's record keeps them apart.
    b = cpu["mapped"][rows[clean]] + cpu["connected"][rows[clean]]
    if len(a) == 0:
        return
    print("mean GPU %s  CPU %s  ratio %.6f" % (a.mean(0), b.mean(0), a.mean() / b.mean()))
    rel = np.abs(a - b).max(1) / np.maximum(np.abs(b).max(1), 1e-6)
    for q in (0.5, 0.9, 0.99, 0.999, 1.0):
        print("  relative difference, quantile %.3f: %.3e" % (q, np.quantile(rel, q)))
    print("  events above 1e-3: %d (%.4f %%), above 1e-2: %d" % ((rel > 1e-3).sum(), 100.0 * (rel > 1e-3).sum() / rel.size, (rel > 1e-2).sum()))
    names = ["support triangles", "clip edges", "box tests", "boxes skipped", "support requests", "support success", "area draws",
             "area proposals", "patches lit", "patches in shadow", "patches mixed", "bin visibility lines"]
    print("work by function (events with all pairs done): CPU total / GPU total / events whose count differs")
    cw = cpu["counts"][rows[clean]]
    gw = gpu["work"][clean].astype(np.int64)
    for k, name in enumerate(names):
        print("  %-22s %12d %12d %10d" % (name, cw[:, k].sum(), gw[:, k].sum(), (cw[:, k] != gw[:, k]).sum()))
    extra = ["map asked", "map seen", "map hidden", "map unsure", "patch unsure", "patch probes"] + ["unsure: reason %d" % r for r in range(11)]
    print("GPU only (the CPU dump has no look-up counts): total over the events with all pairs done")
    for k, name in enumerate(extra):
        if gw[:, 12 + k].sum() > 0:
            print("  %-22s %12d" % (name, gw[:, 12 + k].sum()))
    if len(sys.argv) > 5:
        from PIL import Image
        w, h = int(sys.argv[3]), int(sys.argv[4])
        diff = np.zeros(w * h, np.float32)
        diff[np.nonzero(clean)[0]] = (a - b).mean(1)
        diff = diff.reshape(h, w)
        scale = np.abs(diff).max() if np.abs(diff).max() > 0 else 1
        img = np.clip(0.5 + 0.5 * diff / scale, 0, 1)
        Image.fromarray((img * 255).astype(np.uint8)).save(sys.argv[5])
        gpu_pic = np.zeros(w * h, np.float32)
        gpu_pic[np.nonzero(clean)[0]] = a.mean(1)
        cpu_pic = np.zeros(w * h, np.float32)
        cpu_pic[np.nonzero(clean)[0]] = b.mean(1)
        top = max(float(cpu_pic.max()), 1e-6)
        both = np.concatenate([cpu_pic.reshape(h, w), gpu_pic.reshape(h, w)], axis=1)
        Image.fromarray((np.clip(both / top, 0, 1) ** 0.45 * 255).astype(np.uint8)).save(sys.argv[5].replace(".png", "_pictures.png"))


if __name__ == "__main__":
    main()
