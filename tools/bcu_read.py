"""Reads sections of a .bcu container into numpy arrays (checks and comparisons by hand): bcu_read.Container(path)[name]."""
import struct
import numpy as np

TYPES = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, np.float32]


class Container:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(64)
        magic, version, count, table = struct.unpack_from("<8sIIQ", head, 0)
        assert magic == b"BCUFILE1"
        self.entries = {}
        with open(path, "rb") as f:
            f.seek(table)
            raw = f.read(128 * count)
        for k in range(count):
            name = raw[k * 128:k * 128 + 64].split(b"\0")[0].decode()
            t, cols, rows, offset, nbytes = struct.unpack_from("<IIQQQ", raw, k * 128 + 64)
            self.entries[name] = (TYPES[t], cols, rows, offset)
        self.map = np.memmap(path, dtype=np.uint8, mode="r")

    def __getitem__(self, name):
        t, cols, rows, offset = self.entries[name]
        n = rows * cols
        a = self.map[offset:offset + n * np.dtype(t).itemsize].view(t)
        return a.reshape(rows, cols) if cols > 1 else a

    def __contains__(self, name):
        return name in self.entries
