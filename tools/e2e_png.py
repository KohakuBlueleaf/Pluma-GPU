#!/usr/bin/env python3
"""e2e_png.py IN OUT.png: a picture as a PNG, standard library only. IN is a .ppm (8-bit, P6) or a .npy (float32, H x W x 3, the radiance;
shown by the project's tone rule: 255 clip(x, 0, 1)^(1 / 2.2))."""
import array, ast, struct, sys, zlib

def read_ppm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"P6"
        w, h = map(int, f.readline().split())
        f.readline()
        return w, h, f.read()

def read_npy_numpy(path):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    a = np.load(path)
    h, w = a.shape[0], a.shape[1]
    shown = np.empty((h, w, 3), np.uint8)
    def part(r0, r1):   # (the rows of one thread: the same arithmetic as the whole at once)
        x = a[r0:r1, :, :3].astype(np.float32)
        shown[r0:r1] = (255.0 * np.clip(x, 0.0, 1.0) ** np.float32(1.0 / 2.2) + 0.5).astype(np.uint8)
    n = min(16, max(1, h // 64))
    cuts = [h * i // n for i in range(n + 1)]
    with ThreadPoolExecutor(n) as pool:
        list(pool.map(lambda i: part(cuts[i], cuts[i + 1]), range(n)))
    return w, h, shown.tobytes()

def read_npy(path):
    try:
        return read_npy_numpy(path)
    except ImportError:
        pass
    return read_npy_loop(path)

def read_npy_loop(path):
    with open(path, "rb") as f:
        assert f.read(6) == b"\x93NUMPY"
        major = f.read(2)[0]
        n = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        head = ast.literal_eval(f.read(n).decode("latin1"))
        assert head["descr"] == "<f4" and not head["fortran_order"] and len(head["shape"]) == 3
        h, w, c = head["shape"]
        a = array.array("f")
        a.frombytes(f.read(h * w * c * 4))
        if sys.byteorder != "little":
            a.byteswap()
        px = bytearray()
        for i in range(0, len(a), c):
            for k in range(3):
                v = min(max(a[i + k], 0.0), 1.0)
                px.append(int(255.0 * v ** (1.0 / 2.2) + 0.5))
        return w, h, bytes(px)

def deflate_parallel(raw, level):
    """One zlib stream made by threads: the data cut in pieces of 1 MB, each deflated on its own (a full flush ends each, so that the pieces join), the stream's two checksum
    words made once; any inflate reads it as the single stream zlib.compress would make (the bytes differ, the decoded picture does not)."""
    from concurrent.futures import ThreadPoolExecutor
    size = 1 << 20
    pieces = [raw[i:i + size] for i in range(0, len(raw), size)] or [b""]
    def one(i):
        c = zlib.compressobj(level, zlib.DEFLATED, -15)
        return c.compress(pieces[i]) + c.flush(zlib.Z_FULL_FLUSH if i + 1 < len(pieces) else zlib.Z_FINISH)
    with ThreadPoolExecutor(min(16, len(pieces))) as pool:
        parts = list(pool.map(one, range(len(pieces))))
    return b"\x78\x9c" + b"".join(parts) + struct.pack(">I", zlib.adler32(raw) & 0xFFFFFFFF)

def write_png(path, w, h, rgb):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", deflate_parallel(raw, 6)) + chunk(b"IEND", b""))

w, h, rgb = (read_npy if sys.argv[1].endswith(".npy") else read_ppm)(sys.argv[1])
write_png(sys.argv[2], w, h, rgb)
