#!/usr/bin/env python3
"""e2e_pictures.py OUTDIR SCENE:GPU.npy:CPU.npy:REF.npy ...: for each scene the three radiance pictures (H x W x 3) as PNGs with the project's tone rule
(255 clip(x, 0, 1)^(1 / 2.2), the same as tools/e2e_png.py: SCENE_gpu.png, SCENE_cpu.png, SCENE_ref.png) and OUTDIR/psnr.txt: the PSNR (dB, 8-bit pictures after the
tone rule, peak 255, the three channels together) of the one command's picture and of the CPU program's against the reference, and of the first two against each other."""
import os, struct, sys, zlib
import numpy as np

def tone(a):
    a = np.asarray(a, dtype=np.float32)[:, :, :3]
    return (255.0 * np.clip(a, 0.0, 1.0) ** np.float32(1.0 / 2.2) + 0.5).astype(np.uint8)

def write_png(path, img):
    h, w, _ = img.shape
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 200.0 if mse == 0 else 10.0 * np.log10(255.0 * 255.0 / mse)

def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    lines = ["scene\tone command vs reference\tCPU program vs reference\tone command vs CPU program\tone command at lowest vs reference\t(dB, 8-bit after the tone rule, 1920x1080)"]
    for item in sys.argv[2:]:
        scene, g, c, r, *low = item.split(":")   # an optional fifth picture: the one command at the lowest preset (SCENE_gpu_lowest.png)
        pics = {k: tone(np.load(p)) for k, p in (("gpu", g), ("cpu", c), ("ref", r))}
        if low:
            pics["gpu_lowest"] = tone(np.load(low[0]))
        for k, img in pics.items():
            write_png(os.path.join(out, "%s_%s.png" % (scene, k)), img)
        lines.append("%s\t%.2f\t%.2f\t%.2f\t%s" % (scene, psnr(pics["gpu"], pics["ref"]), psnr(pics["cpu"], pics["ref"]), psnr(pics["gpu"], pics["cpu"]),
                                                  "%.2f" % psnr(pics["gpu_lowest"], pics["ref"]) if low else ""))
    with open(os.path.join(out, "psnr.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

main()
