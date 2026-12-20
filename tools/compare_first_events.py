#!/usr/bin/env python3
"""compare_first_events.py CPU.fe GPU.fe: the map of first events of the camera lines, the CPU's against the device's.

Counts the lines where the kind, the cell, the piece or the side differ, and the distance difference relative to the
distance; lists the first few differing lines. A line whose cell or piece differs is a difference of kind to look into.
"""
import sys

import numpy as np

DT = np.dtype([("kind", "i4"), ("cell", "i4"), ("piece", "i4"), ("side", "i4"), ("dist", "f4"), ("pt", "f4", 3),
               ("passes", "i4"), ("face", "i4")])


def load(path):
    raw = open(path, "rb").read()
    w, h = np.frombuffer(raw[:8], np.int32)
    return int(w), int(h), np.frombuffer(raw[8:], DT)


def main():
    wa, ha, a = load(sys.argv[1])
    wb, hb, b = load(sys.argv[2])
    assert (wa, ha) == (wb, hb) and len(a) == len(b)
    n = len(a)
    ev = (a["kind"] == 1) & (b["kind"] == 1)
    d_kind = a["kind"] != b["kind"]
    d_cell = a["cell"] != b["cell"]
    d_piece = ev & (a["piece"] != b["piece"])
    d_side = ev & (a["side"] != b["side"])
    d_pass = a["passes"] != b["passes"]
    any_diff = d_kind | d_cell | d_piece | d_side
    print(f"{n} lines: kind differs {d_kind.sum()}, cell {d_cell.sum()}, piece {d_piece.sum()}, side {d_side.sum()}, "
          f"cells passed {d_pass.sum()}; any {any_diff.sum()} ({100.0 * any_diff.mean():.4f} %)")
    both = ~any_diff & (a["kind"] != 0)
    rel = np.abs(a["dist"][both] - b["dist"][both]) / np.maximum(np.abs(a["dist"][both]), 1e-30)
    if rel.size:
        print(f"distance, relative: median {np.median(rel):.2e} 99th {np.percentile(rel, 99):.2e} max {rel.max():.2e}")
    for q in np.flatnonzero(any_diff)[:8]:
        print(f"  line {q} (x={q % wa} y={q // wa}): cpu {a[q]['kind']},{a[q]['cell']},{a[q]['piece']},{a[q]['side']},"
              f"{a[q]['dist']:.6f}  gpu {b[q]['kind']},{b[q]['cell']},{b[q]['piece']},{b[q]['side']},{b[q]['dist']:.6f}")
    return 0 if not any_diff.any() else 1


if __name__ == "__main__":
    sys.exit(main())
