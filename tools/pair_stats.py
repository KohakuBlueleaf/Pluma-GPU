#!/usr/bin/env python3
"""pair_stats.py LOG...: the pencil pair counters of a private instrumented build (the PAIRSTAT lines of its last print), as the shares asked for in out/PROFILE.md."""
import sys


def lanes(d, slot, what):
    steps, inverse = d.get(slot, 0), d.get(slot + 1, 0)
    if steps and inverse:
        print("  active lanes a warp (mean over the warp's steps) in %s: %.1f of 32 (%d thread steps)" % (what, steps / (inverse / 1048576.0), steps))


def main():
    for path in sys.argv[1:]:
        lines = [l.split() for l in open(path) if l.startswith("PAIRSTAT")]
        d = {int(l[1]): int(l[2]) for l in lines[-96:]}
        g = lambda i: d.get(i, 0)
        pairs = g(24)
        print("== %s: pencil pairs %d" % (path, pairs))
        lanes(d, 88, "the ring search of the pairs' ramp (lit_for calls)")
        lanes(d, 90, "the ring search of the patch probes")
        lanes(d, 92, "the strips' cone tests (strip_run)")
        print("  pairs ended: dark term %.2f %%, patch lit %.2f %%, patch shadow %.2f %%, map seen 1 %.2f %%, map hidden 0 %.2f %%, map unsure (line) %.2f %%, map fractional %.2f %%" % tuple(
            100.0 * g(i) / pairs for i in (25, 26, 27, 28, 29, 30, 31)))
        asked = g(32)
        if asked == 0 or g(0) == 0:
            print("  no pair asks the ramp")
            continue
        print("  ramp asked (answer 0 or 1 with an edge row): %d (%.2f %% of pairs); ended at 1: %.2f %%, 0: %.2f %%, fractional: %.2f %%, deferred to the own shadows: %.2f %% (of those asked)" % (
            asked, 100.0 * asked / pairs, 100.0 * g(33) / asked, 100.0 * g(34) / asked, 100.0 * g(35) / asked, 100.0 * g(36) / asked))
        for tag, o in (("pairs' ramp", 0), ("patch probes' ramp", 48)):
            e = g(o + 0)
            print("  %s: calls %d (parallel %d, point/spot %d); parallel ones end: at the nearest test %.2f %%, at the start cell %.2f %%, ring search without an edge %.2f %%, best >= half or footprint outside %.2f %%, with a share %.2f %% (fractional %.2f %%)" % (
                tag, g(o + 16), g(o + 17), g(o + 18), 100.0 * g(o + 2) / e, 100.0 * g(o + 3) / e, 100.0 * g(o + 4) / e, 100.0 * g(o + 5) / e, 100.0 * g(o + 6) / e, 100.0 * g(o + 7) / e))
            reached = e - g(o + 2) - g(o + 3)
            ring_calls = reached
            if ring_calls > 0:
                print("    map cells read: ring search %.1f a call (largest %d), footprint %.1f a call over the %d that reach it (largest %d), the two together largest %d" % (
                    g(o + 8) / ring_calls, g(o + 10), g(o + 9) / max(1, g(o + 6)), g(o + 6), g(o + 11), g(o + 12)))
                print("    cells a pair: ring %.1f + footprint %.1f = %.1f (over the %d calls of this kind)" % (g(o + 8) / e, g(o + 9) / e, (g(o + 8) + g(o + 9)) / e, e))


main()
