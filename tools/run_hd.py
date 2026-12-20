#!/usr/bin/env python3
"""run_hd.py [--device=2] [--scenes=A,B] [--table=out/table/hd.txt]: read_gpu --profile at 1920 x 1080 of every scene with the four readers (flight g2, flight g1,
ray g1, field g1), one at a time under the timing lock. The table has, a line each: the whole time (loading and read), the read alone, the stages' times, and
the most the device held. The logs are out/table/hd_SCENE_READER.log."""
import argparse
import re
import subprocess
import time

SCENES = ["two_lamps", "blog_mirror", "blog_spheres", "reading_room", "workshop", "arcade"]
READERS = [("flight_g2", ["--reader=flight", "--g=2", "--preset=lowest", "--max-events=0"]), ("flight_g1", ["--reader=flight", "--g=1", "--preset=lowest", "--max-events=0"]),
           ("ray_g1", ["--reader=ray", "--g=1", "--preset=lowest", "--max-events=0", "--shell=2"]), ("field_g1", ["--reader=field", "--g=1", "--max-events=0"])]
CPU = {"two_lamps": 4.2, "blog_mirror": 8.1, "blog_spheres": 19.0, "reading_room": 664.6, "workshop": 31.4, "arcade": 302.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="2")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--table", default="out/table/hd.txt")
    ap.add_argument("--binary", default="build/cuda/read_gpu")
    ap.add_argument("--prefix", default="", help="a command prefix that gives the card")
    ap.add_argument("--parse-only", action="store_true", help="read the logs again, run nothing")
    args = ap.parse_args()
    lines = []
    for scene in args.scenes.split(","):
        for name, opts in READERS:
            log = "out/table/hd_%s_%s.log" % (scene, name)
            cmd = args.prefix.split() + [args.binary, "out/fe2/%s.bcu" % scene, "1920", "1080", "--device=" + args.device,
                   "--profile"] + opts
            t = time.time()
            code = 0
            if not args.parse_only:
                with open(log, "w") as f:
                    code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
            text = open(log).read()
            wall = re.search(r"wall: loading ([\d.]+) s, preparation ([\d.]+) s, the read ([\d.]+) s", text)
            held = re.search(r"the device held at most ([\d.]+) above", text)
            stages = []
            for m in re.finditer(r"^(\S[^\n]*?)\s{2,}(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)$", text, re.M):
                stages.append("%s %.0f" % (m.group(1), float(m.group(5))))
            head = "%-13s %-10s exit %d" % (scene, name, code)
            if wall:
                head += ", loading %.1f s, read %.1f s" % (float(wall.group(1)), float(wall.group(3)))
                if name == "flight_g2":
                    head += " (CPU default flight %.1f s)" % CPU[scene]
            if held:
                head += ", device held at most %s MB" % held.group(1)
            lines.append(head)
            lines.append("    stages ms: " + "; ".join(stages))
            with open(args.table, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(head, flush=True)


main()
