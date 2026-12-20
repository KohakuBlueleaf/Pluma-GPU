#!/usr/bin/env python3
"""e2e_check_npy.py SCENE GPU.npy HOST.npy [PREVIOUS.npy [PREVIOUS_PSNR_TO_HOST]]: the frame's check of the one command's picture at 1920 x 1080 against the host program's
(the CPU program's own picture of the same scene) and, when given, against the last accepted picture of the command. One line: PSNR (8-bit after the tone rule, peak
255), relative MSE of the radiance (mean (a - b)^2 / mean(b)^2), the ratio of the means, for each pair, and a verdict: against the previous picture the same scene
and settings must agree to rounding of the order of sums (relative MSE under 1e-4: a change of the maths shows far above it); against the host the PSNR must not fall
more than 1 dB below the previous picture's PSNR to the host (the picture is noisy at its preset: the host's own is a different draw) and the mean must agree to 1 %."""
import sys
import numpy as np

def tone(a):
    return (255.0 * np.clip(np.asarray(a, np.float32)[:, :, :3], 0, 1) ** np.float32(1 / 2.2) + 0.5).astype(np.uint8)

def pair(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    rel = np.mean((a64 - b64) ** 2) / max(np.mean(b64) ** 2, 1e-30)
    m = np.mean((tone(a).astype(np.float64) - tone(b).astype(np.float64)) ** 2)
    return (200.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)), rel, float(np.mean(a64) / max(np.mean(b64), 1e-30))

scene, g, h = sys.argv[1:4]
G, H = np.load(g), np.load(h)
psnr_h, rel_h, ratio_h = pair(G, H)
text = "%s: against the host program: PSNR %.2f dB, relative MSE %.3e, mean ratio %.4f" % (scene, psnr_h, rel_h, ratio_h)
ok = abs(ratio_h - 1) < 0.01
if len(sys.argv) > 4:
    P = np.load(sys.argv[4])
    psnr_p, rel_p, ratio_p = pair(G, P)
    text += "; against the last accepted picture: PSNR %.2f dB, relative MSE %.3e, mean ratio %.6f" % (psnr_p, rel_p, ratio_p)
    ok = ok and rel_p < 1e-4
    if len(sys.argv) > 5:
        ok = ok and psnr_h >= float(sys.argv[5]) - 1.0
print(text + "  ->  " + ("PASS" if ok else "LOOK HERE"))
sys.exit(0 if ok else 1)
