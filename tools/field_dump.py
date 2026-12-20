"""Reads the CPU's Field dump (export_read --field-dump): the picture, the path bits and the first cell of every pixel."""
import numpy as np

PIXEL = np.dtype([("mean", "f4", 3), ("path", "i4"), ("cell", "i4")])


def load(path):
    raw = open(path, "rb").read()
    w, h = np.frombuffer(raw[:8], np.int32)
    n = int(w) * int(h)
    pixels = np.frombuffer(raw[8:8 + n * PIXEL.itemsize], PIXEL)
    assert len(raw) == 8 + n * PIXEL.itemsize
    return int(w), int(h), pixels
