#!/usr/bin/env python3
"""run_round.py ROUND [--scenes=A,B] [--settings=P5,lowest] [--prefix=CMD] [--binary=build/cuda/read_gpu] [--containers=out/fe4,out/fe4e]: measures a state of the read the same way every time
(1920 x 1080, Flight, reps = 1, the default cap of 8 events a path; `--options=--max-events=0` measures no cap, lat = 1) at each of the settings (a --preset name: from round 31 the baseline is P5 and
"lowest", the rounds' old setting, is recorded beside it), in all eighteen scenes that have a 1080p reference, and writes out/rounds/ROUND/table.txt: first the rounds' table (a row a scene, the median
read of each setting and the largest memory held), then the details. Per scene and setting: three runs without the profile (the median of the read times is the number) and one with --profile (the
stages, the largest memory, the lines and pairs a pixel); the first setting (P5) of the --detail scenes also one under nsys (the share of the window with a kernel on the card, the launches, the
synchronising calls). Every log and report is kept in the round's folder; an existing round is never overwritten. Run it where the card is (--prefix: a command that gives the card)."""
import argparse
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsys_summary  # noqa: E402

SCENES = ["arcade", "big_lamp", "blog_bleed", "blog_ladder", "blog_mirror", "blog_nextroom", "blog_spheres", "dining_close", "dining_overview", "enclosure", "reading_room", "slit", "small_lamp", "steps",
          "three_rooms", "two_boxes", "two_lamps", "workshop"]
DETAIL = ["two_lamps", "blog_mirror", "blog_spheres", "reading_room", "workshop", "arcade", "blog_ladder", "big_lamp"]
WIDTH, HEIGHT = 1920, 1080
OPTIONS = ["--reader=flight", "--device=0"]


def run(cmd, log):
    with open(log, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def read_time(log):
    m = re.search(r"wall: loading ([\d.]+) s, preparation ([\d.]+) s, the read ([\d.]+) s", open(log).read())
    c = re.search(r"the picture to the host ([\d.]+) s", open(log).read())
    return (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(c.group(1)) if c else float("nan")) if m else (None, None, None, None)  # loading, preparation, read, copy


def container(folders, scene):
    for f in folders:
        if os.path.exists("%s/%s.bcu" % (f, scene)):
            return "%s/%s.bcu" % (f, scene)
    sys.exit("run_round: no container of %s in %s" % (scene, ", ".join(folders)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--settings", default="P5,lowest", help="the --preset names measured, the first is the baseline")
    ap.add_argument("--detail", default=",".join(DETAIL), help="the scenes whose first setting is also run under nsys")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--binary", default="build/cuda/read_gpu")
    ap.add_argument("--nsys", default="nsys")
    ap.add_argument("--trace", default="cuda", help="nsys --trace (cuda,nvtx with the profiling build)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--containers", default="out/fe4,out/fe4e", help="the folders of the scenes' containers (the first that has the scene)")
    ap.add_argument("--options", default="", help="more options of read_gpu")
    args = ap.parse_args()
    folder = "out/rounds/" + args.round
    if os.path.exists(folder + "/table.txt"):
        sys.exit("run_round: %s exists: a round is never overwritten" % folder)
    os.makedirs(folder, exist_ok=True)
    prefix = args.prefix.split()
    pixels = WIDTH * HEIGHT
    settings = args.settings.split(",")
    folders = args.containers.split(",")
    detail_scenes = args.detail.split(",")
    summary, details = {}, []

    def write():
        head = ["%-16s" % "scene" + "".join("%16s" % ("%s read ms" % st) for st in settings) + "".join("%12s" % ("%s MB" % st) for st in settings)]
        for scene, v in summary.items():
            head.append("%-16s" % scene + "".join("%16s" % ("%.0f" % (1000 * v[st][0]) if st in v and v[st][0] == v[st][0] else "-") for st in settings) + "".join("%12s" % (v[st][1] if st in v else "-") for st in settings))
        with open(folder + "/table.txt", "w") as f:
            f.write("\n".join(head) + "\n\n" + "\n".join(details) + "\n")

    for scene in args.scenes.split(","):
        summary[scene] = {}
        for k, setting in enumerate(settings):
            path = container(folders, scene)
            base = prefix + [args.binary, path, str(WIDTH), str(HEIGHT)] + OPTIONS + ["--preset=" + setting] + args.options.split()
            tag = "%s_%s" % (scene, setting)
            times, loads, preps, copies, codes = [], [], [], [], []
            for i in range(args.runs):
                log = "%s/%s_run%d.log" % (folder, tag, i + 1)
                codes.append(run(base, log))
                load, prep, t, copy = read_time(log)
                if t is not None:
                    copies.append(copy)
                    times.append(t)
                    loads.append(load)
                    preps.append(prep)
            log = "%s/%s_profile.log" % (folder, tag)
            codes.append(run(base + ["--profile"], log))
            text = open(log).read()
            stages = []
            items = {}
            for m in re.finditer(r"^(\S[^\n]*?)\s{2,}(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)$", text, re.M):
                stages.append("%s %.0f" % (m.group(1), float(m.group(5))))
                items[m.group(1)] = int(m.group(3))
            held = re.search(r"the device held at most ([\d.]+) above", text)
            prof_read = re.search(r"wall: loading ([\d.]+) s, preparation ([\d.]+) s, the read ([\d.]+) s", text)
            ns = None
            if k == 0 and scene in detail_scenes:
                nlog = "%s/%s_nsys.log" % (folder, tag)
                out = "%s/%s_nsys" % (folder, tag)
                codes.append(run(prefix + [args.nsys, "profile", "-o", out, "--force-overwrite=true", "--trace=" + args.trace, "--sample=none", "--cpuctxsw=none", "--export=sqlite"] + base[len(prefix):], nlog))
                ns = nsys_summary.summarize(out + ".sqlite") if os.path.exists(out + ".sqlite") else None
            med = statistics.median(times) if times else float("nan")
            summary[scene][setting] = (med, held.group(1) if held else "?")
            row = "%-13s %-7s read %.3f s (runs %s; preparation %.3f s; the picture to the host %.3f s; loading %.2f s); exit %s" % (
                scene, setting, med, ", ".join("%.3f" % t for t in times), statistics.median(preps) if preps else float("nan"), statistics.median(copies) if copies else float("nan"),
                statistics.median(loads) if loads else float("nan"), "".join(str(min(c, 9)) for c in codes))
            row += "; largest device memory held %s MB" % (held.group(1) if held else "?")
            row += "; lines a pixel %.2f, pairs a pixel %.3f, visibility lines a pixel %.3f" % (
                items.get("walk", 0) / pixels, int((re.search(r"pencil pairs (\d+)", text) or [0, 0])[1]) / pixels, items.get("direct: visibility lines", 0) / pixels)
            if ns:
                row += "; kernel on the card %.1f %% of the %.2f s window, launches %d, synchronising calls %d (%.2f s), allocations and frees %d" % (
                    ns["share"], ns["window"], ns["launches"], ns["syncs"], ns["sync_time"], ns["allocs"])
            details.append(row)
            details.append("    profile run (loading %s s, preparation %s s, read %s s), stages ms: %s" % (prof_read.group(1) if prof_read else "?", prof_read.group(2) if prof_read else "?",
                                                                                                 prof_read.group(3) if prof_read else "?", "; ".join(stages)))
            if ns:
                details.append("    top kernels under nsys (launches, s): " + "; ".join("%s %d, %.3f" % (re.sub(r"\(.*", "", n).split("::")[-1][:40], c, t / 1e9) for n, (c, t, mx) in ns["kernels"][:6]))
            write()
            print(row, flush=True)


main()
