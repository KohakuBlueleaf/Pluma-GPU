#!/usr/bin/env python3
"""profile_ncu.py ROOT [--run]: from the nsys records of ROOT (A_flight_r1 and C_ray_r1, reading_room, workshop and arcade), the list of the kernels that take 2 % or more of the frame's kernel
time (by name; the OptiX launches by raygen), the largest launch of each, and one ncu run of that launch (the same program, the profiling build, a whole card, the launch skipped to by its place
among the launches of the same name). Writes ROOT/ncu/jobs.txt (the plan) and, with --run, ROOT/ncu/TAG_SCENE__KERNEL.{ncu-rep,csv,log}. Run it on the machine of the card."""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profile_lib as P  # noqa: E402

NCU = "/opt/nvidia/nsight-compute/2025.3.1/ncu"
CARD = os.environ.get("CARD_PREFIX", "")
BINARY = "build/nvtx/read_gpu"
SETS = [("flight", "A_flight_r1", "--reader=flight"), ("ray", "C_ray_r1", "--reader=ray --shell=1")]
SCENES = ["reading_room", "workshop", "arcade"]
SHARE = 2.0
COUNT = 1  # the launches measured from the one skipped to (ray4_ncu.py measures a window)
STALLS = ["barrier", "branch_resolving", "dispatch_stall", "drain", "imc_miss", "lg_throttle", "long_scoreboard", "math_pipe_throttle", "membar", "mio_throttle", "misc",
          "no_instruction", "not_selected", "selected", "short_scoreboard", "sleeping", "tex_throttle", "wait"]
METRICS = ["gpu__time_duration.sum", "launch__grid_size", "launch__block_size", "launch__thread_count", "launch__registers_per_thread", "launch__stack_size",
           "launch__shared_mem_per_block", "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps", "launch__occupancy_limit_blocks",
           "launch__waves_per_multiprocessor", "sm__maximum_warps_per_active_cycle_pct", "sm__warps_active.avg.pct_of_peak_sustained_active", "smsp__inst_executed.sum",
           "sm__inst_executed.avg.per_cycle_active", "smsp__issue_active.avg.pct_of_peak_sustained_active", "smsp__thread_inst_executed_per_inst_executed.ratio",
           "sm__cycles_active.avg.pct_of_peak_sustained_elapsed", "l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct", "dram__bytes_read.sum", "dram__bytes_write.sum",
           "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
           "smsp__inst_executed_op_local_ld.sum", "smsp__inst_executed_op_local_st.sum", "smsp__inst_executed_op_global_ld.sum"] + \
          ["smsp__average_warps_issue_stalled_%s_per_issue_active.ratio" % k for k in STALLS]


def slug(label):
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def plan(root):
    jobs = []
    for tag, folder, options in SETS:
        for scene in SCENES:
            path = "%s/%s/%s_nsys.sqlite" % (root, folder, scene)
            if not os.path.exists(path):
                continue
            run = P.Run(path)
            _, frame = run.frame()
            total = sum(k["dur"] for k in frame)
            by = {}
            for k in run.kernels:  # the places among the launches of one name count from the first launch of the process
                pass
            groups = {}
            for k in frame:
                groups.setdefault(k["label"], []).append(k)
            for label, ks in sorted(groups.items(), key=lambda g: -sum(k["dur"] for k in g[1])):
                share = 100.0 * sum(k["dur"] for k in ks) / total
                if share < SHARE:
                    continue
                big = max(ks, key=lambda k: k["dur"])
                if big["ray"]:
                    same = [k for k in run.kernels if k["ray"] == big["ray"]]
                    mode = "nvtx"
                    pattern = big["ray"] + "/"
                else:
                    same = [k for k in run.kernels if k["fn"] == big["fn"]]
                    mode = "name"
                    pattern = big["fn"]
                skip = [k["corr"] for k in sorted(same, key=lambda k: k["corr"])].index(big["corr"])
                jobs.append({"tag": tag, "scene": scene, "label": label, "share": share, "mode": mode, "pattern": pattern, "skip": skip, "options": options,
                             "grid": big["grid"][0], "block": big["block"][0], "dur": big["dur"], "launches": len(ks), "container": "out/fe4/%s.bcu" % scene})
    return jobs


def run_job(root, j):
    base = "%s/ncu/%s_%s__%s" % (root, j["tag"], j["scene"], slug(j["label"]))
    if j["mode"] == "nvtx":
        select = "--nvtx --nvtx-include \"%s\"" % j["pattern"]
    else:
        select = "--kernel-name-base function --kernel-name \"regex:^%s$\"" % j["pattern"]
    inner = ("sudo -n env CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=PCI_BUS_ID %s %s --clock-control none --launch-skip %d --launch-count %d --metrics %s -f -o %s %s %s 1920 1080 --device=0 --g=1 %s"
             % (NCU, select, j["skip"], COUNT, ",".join(METRICS), base, BINARY, j["container"], j["options"]))
    log = open(base + ".log", "w")
    subprocess.run(CARD.split() + ["bash", "-c", inner], stdout=log, stderr=subprocess.STDOUT)
    log.close()
    me = os.popen("id -un").read().strip()
    subprocess.run(["sudo", "-n", "chown", "%s:%s" % (me, me), base + ".ncu-rep"], stderr=subprocess.DEVNULL)
    with open(base + ".csv", "w") as f:
        subprocess.run(["sudo", "-n", NCU, "-i", base + ".ncu-rep", "--page", "raw", "--csv", "--print-units", "base"], stdout=f, stderr=subprocess.DEVNULL)
    subprocess.run(["sudo", "-n", "chown", "%s:%s" % (me, me), base + ".csv"], stderr=subprocess.DEVNULL)


def main():
    root = sys.argv[1]
    os.makedirs(root + "/ncu", exist_ok=True)
    only = [a for a in sys.argv[2:] if not a.startswith("--")]
    jobs = plan(root)
    with open(root + "/ncu/jobs.txt", "w") as f:
        for j in jobs:
            f.write("%s %s %-30s share %5.1f %% launches %4d largest %.3f ms grid %d block %d: %s %s skip %d\n" % (j["tag"], j["scene"], j["label"], j["share"], j["launches"], j["dur"] / 1e6,
                                                                                                           j["grid"], j["block"], j["mode"], j["pattern"], j["skip"]))
    print("%d jobs" % len(jobs))
    if "--run" in sys.argv:
        for n, j in enumerate(jobs):
            if only and not any(o in "%s_%s" % (j["tag"], j["scene"]) for o in only):
                continue
            run_job(root, j)
            print("done %d/%d %s %s %s" % (n + 1, len(jobs), j["tag"], j["scene"], j["label"]), flush=True)


if __name__ == "__main__":
    main()
