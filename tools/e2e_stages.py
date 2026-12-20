#!/usr/bin/env python3
"""e2e_stages.py LOG [--t0 EPOCH] [--t1 EPOCH] [--png-s S] [--read-log LOG --r0 EPOCH --r1 EPOCH] [--wall S]: the stage table of one run, its rows laid end to
end against the wall of the whole command, every row "device" or "host".

LOG is the log of the solve's program scope_replay (the one command's program, which carries "SCOPE_CLOCK name epoch" stamps and the stages' own lines)
or of read_scene (the CPU alone; no stamps). t0 is the epoch the command was started at, t1 that of the end of the (first) process; --read-log is the
log of read_gpu (the second process of the command), r0 and r1 its launch and its end. The rows are the intervals between the stamps, split by the
stages' own numbers; what a stamped interval holds beyond its named rows is one row "... other" (named for what it is), so the rows add up to the wall by
construction and the size of the "other" rows is the account of the rest. As a module: rows_of(...) gives (key, label, seconds, where) tuples."""
import re, sys

def parse_opts(args):
    opt = {"--t0": None, "--t1": None, "--png-s": "0", "--read-log": None, "--r0": None, "--r1": None, "--wall": None, "--lamp": "0", "--peak-mb": None}
    pos = []
    i = 0
    while i < len(args):
        if args[i] in opt:
            opt[args[i]] = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    return pos, opt

def clock(text, name):
    m = re.search(r"SCOPE_CLOCK %s ([\d.]+)" % re.escape(name), text)
    return float(m.group(1)) if m else None

def rows_of(log, t0=None, t1=None, png_s=0.0, read_log=None, r0=None, r1=None, wall=None, lamp_device=False):
    text = open(log, errors="replace").read()
    lines = text.splitlines()
    marks = []
    for line in lines:
        m = re.match(r"\[\s*([\d.]+) s\] begin: (.*)$", line)
        if m:
            marks.append((float(m.group(1)), m.group(2)))
    t_last = marks[-1][0] if marks else 0.0
    def span(name):
        for k, (t, n) in enumerate(marks):
            if n == name:
                return (marks[k + 1][0] if k + 1 < len(marks) else t_last) - t
        return None
    rows = []
    def add(key, label, sec, where):
        rows.append((key, label, sec, where))
    def num(pattern, group=1, default=None):
        m = re.search(pattern, text)
        return float(m.group(group)) if m else default
    launch = num(r"LAUNCH_CLOCK ([\d.]+)")
    c_main, c_fb, c_fe, c_sb, c_se, c_re = (clock(text, k) for k in ("main", "frame_begin", "frame_end", "scope_begin", "scope_end", "readout_end"))
    c_sm, c_fm, c_fo, c_ry = (clock(text, k) for k in ("scene_made", "front_made", "formula_end", "rays_end"))
    c_st, c_tb, c_te = (clock(text, k) for k in ("stages_end", "tables_begin", "tables_end"))
    # the exporter ends the program as soon as the container is written (EXPORT_AT: milliseconds after the scope's end)
    at = re.search(r"EXPORT_AT ms_after_scope=([\d.]+)", text)
    if c_re is None and at and c_se is not None:
        c_re = c_se + float(at.group(1)) / 1000
    stamped = None not in (c_main, c_fb, c_fe, c_sb, c_se, c_re)
    setup = re.search(r"setup ([\d.]+) ms \(scene and cells ([\d.]+), table ([\d.]+), rest of the assembly ([\d.]+)\)", text)
    loaded = num(r"loaded ([\d.]+) s")
    front = re.search(r"FRONT front=(\w+) kind=(\w+): shared stages \(scene to the assembly's end\) ([\d.]+) s, the cells' own stage \(builder and channels\) ([\d.]+) s", text)
    shared = float(front.group(3)) if front else None
    own_stage = float(front.group(4)) if front else None
    drv = re.search(r"formula=([\w,]+): the driver ([\d.]+) s \(patches ([\d.]+) by (\w+), tau ([\d.]+) by (\w+), operator ([\d.]+) by (\w+).*?prepare_operators ([\d.]+) s", text)
    scope = re.search(r"SCOPE_END pass=\d+ .* ns=(\d+),(\d+),(\d+),(\d+),(\d+),(\d+)", text)
    before = {m.group(1): float(m.group(2)) / 1000 for m in re.finditer(r"SCOPE_BEFORE stage=(.+?) ms=([\d.]+)", text)}
    ro = {k: float(v) / 1000 for k, v in re.findall(r"(\w+)=([\d.]+)", (re.search(r"SCOPE_READOUT_MS (.*)", text) or [None, ""])[1])}
    # BOLT_LAMP_DEVICE=1 (the lamp worker's stage): the read's maps are made on the card; the lamp end's own rest stays the host's (its seconds hardly change)
    lamp_dev = lamp_device and "LAMP_DEVICE_REFUSED" not in text
    if scope and stamped:
        ns = [int(x) for x in scope.groups()]
        if t0 is not None and launch is not None:
            add("launch", "the card slot and the process's launch (card prefix, ulimit, exec)", launch - t0, "host")
        elif t0 is not None:
            add("launch", "the process's launch", c_main - t0, "host")
        if launch is not None:
            add("start", "the process's start to its first line (the binary's load)", c_main - launch, "host")
        # the front end: the scene, the assembly, the cells' own stage, what the interval holds beside them
        interval = c_fe - c_fb
        if setup:
            scene_s = float(setup.group(2)) / 1000
            asm_s = (float(setup.group(3)) + float(setup.group(4))) / 1000
            scene_where = "device" if "cut on the device" in text else "host"
            asm_where = "device" if ("hand-over on the device" in text) else "host"
        else:
            asm_s = span("the frame's stage assembly") or 0.0
            scene_s = loaded if loaded is not None else 0.0   # (the host's load line is the scene alone)
            scene_where = asm_where = "host"
        if drv:
            by = {"patches": drv.group(4), "tau": drv.group(6), "operator": drv.group(8)}
            cells_s = float(drv.group(2)) + float(drv.group(9))
            cells_where = "device" if all(v == "device" for v in by.values()) else \
                "device (" + ", ".join(k + " by " + v for k, v in by.items() if v != "device") + ")"
        else:
            cells_s = own_stage or 0.0
            cells_where = "host"
        parts = None not in (c_sm, c_fm, c_fo, c_ry) and setup is not None
        if parts:
            add("scene_prog", "the scene made by the program (load_scene) [the program's]", c_sm - c_fb, "host")
            add("scene", "scene load, cutting into cells [front end]", scene_s, scene_where)
            add("assembly", "assembly: interface, hand-over, empty-space table [front end]", asm_s, asm_where)
            add("front_call", "the device front end's call, other (its context, structures, uploads) [front end]", (c_fm - c_sm) - scene_s - asm_s, "host")
            add("cells", "the cells' own stage (formula kind): patches, tau, operator [front end]", cells_s, cells_where)
            add("formula_other", "the formula stage, other (its views, parts, waits) [front end]", (c_fo - c_fm) - cells_s, "host")
            add("rays", "the cells' ray parts made from their field parts [front end]", c_ry - c_fo, "host")
            add("bind", "binding the frame to the product (carrier, channels objects, emitter points) [frame]", c_fe - c_ry, "host")
        else:
            add("scene", "scene load, cutting into cells", scene_s, scene_where)
            add("assembly", "assembly: interface, hand-over, empty-space table", asm_s, asm_where)
            add("cells", "the cells' own stage (formula kind): patches, tau, operator", cells_s, cells_where)
            add("front_other", "the front end, other (the scene made by the program, its files, waits)", interval - scene_s - asm_s - cells_s, "host")
        # between the frame and the scope: the lamp end and the read maps
        lamp_s, maps_s = before.get("lamp end", 0.0), before.get("read maps", 0.0)
        add("lamp", "lamp end [lamp stage]", lamp_s, "host")
        add("maps", "read maps [lamp stage]", maps_s, "device" if lamp_dev else "host")
        if None not in (c_st, c_tb, c_te):
            add("stages_other", "the stages before the scope, other (cells chosen, relation stage made) [solve]", (c_st - c_fe) - lamp_s - maps_s, "host")
            add("pass_setup", "the pass's set-up before the tables [solve]", c_tb - c_st, "host")
            add("tables", "the scene's tables and the operators' wire to the card (resident::prepare) [solve]", c_te - c_tb, "device")
            add("moments_setup", "the moments' layout and the rest until the scope begins [solve]", c_sb - c_te, "host")
        else:
            add("before_other", "before the scope, other (the stages' set-up, the scene's tables to the card)", (c_sb - c_fe) - lamp_s - maps_s, "host")
        # the scope
        interval = c_se - c_sb
        ch, kept, loop, corr = (ns[1] - ns[0]) / 1e9, (ns[3] - ns[1]) / 1e9, (ns[4] - ns[3]) / 1e9, (ns[5] - ns[4]) / 1e9
        add("channels", "channels", ch, "device" if "CHANNELS_DEVICE" in text else "host")
        add("kept", "kept relation", kept, "device")
        add("loop", "loop", loop, "device")
        add("correction", "correction", corr, "device")
        add("scope_other", "the scope, other (set-up of the solver, uploads before its first stage)", interval - ch - kept - loop - corr, "host")
        # the readout
        interval = c_re - c_se
        between = ro.get("after_scope", 0.0) + ro.get("field_write", 0.0)
        diff = ro.get("differences", 0.0)
        prep = ro.get("inputs", 0.0) + ro.get("reader", 0.0) + ro.get("gather", 0.0)
        em = re.search(r"EXPORT_MS field_reader=([\d.]+) views=([\d.]+) walk=([\d.]+) write=([\d.]+)", text)
        container = None
        if em:
            parts = [float(em.group(k)) for k in range(1, 5)]
            if parts[0] > 1e6:
                # the field reader's lap is not set in the memory path (a garbage number is printed): its constructor and gather lines are used
                fr = re.search(r"EXPORT_FIELD_READER constructor=([\d.]+) build_gather=([\d.]+)", text)
                parts[0] = float(fr.group(1)) + float(fr.group(2)) if fr else 0.0
            container = sum(parts) / 1000
        render = ro.get("render", 0.0)
        files = ro.get("picture_write", 0.0)
        add("between", "between the solve and the picture (G brought down, the host's solve(supplied_field), the field written)", between, "host")
        add("differences", "differences", diff, "host")
        add("prep", "the Reader's preparation and the gather's build", prep, "host")
        used = between + diff + prep + (container or 0.0)
        rp = re.search(r"READ_PATH (memory|file|none)", text)
        wl = re.search(r"wall: loading ([\d.]+) s, preparation ([\d.]+) s, the read ([\d.]+) s, the picture to the host ([\d.]+) s", text)
        if rp and rp.group(1) == "memory" and wl and container is not None:
            # the read in the program that made the frame: the sections made in memory, uploaded, read; no container, no second process
            add("path", "the read's path (READ_PATH): in the program, from the sections in memory", None, "memory")
            add("container", "the frame's sections made in memory (field reader, views, walk) [read worker]", container, "host")
            load_s, prep_s, read_s, down_s = (float(wl.group(k)) for k in range(1, 5))
            add("m_load", "the read: the sections uploaded and the structures built [read worker]", load_s, "device")
            add("m_prepare", "the read: its preparation [read worker]", prep_s, "device")
            add("m_read", "the read: Flight, lowest [read worker]", read_s, "device")
            add("m_down", "the read: the picture to the host [read worker]", down_s, "device")
            add("readout_other", "the readout, other", interval - used - load_s - prep_s - read_s - down_s, "host")
        elif container is not None:
            if rp:
                add("path", "the read's path (READ_PATH): the container's file, read_gpu on it", None, "file")
            add("container", "the container (the exporter: the frame's data written)", container, "host")
            add("readout_other", "the readout, other", interval - used, "host")
        else:
            add("read", "the read (the program's own host read)", render, "host")
            add("files", "the picture's files", files, "host")
            add("readout_other", "the readout, other", interval - used - render - files, "host")
        c_ready = c_re
        exit_row = (t1 - c_re) if t1 is not None else None
    else:
        # read_scene (the CPU alone, or a program without stamps): the marks and the stages' own lines
        add("scene", "scene load, cutting into cells", loaded if loaded is not None else 0.0, "host")
        add("assembly", "assembly: interface, hand-over, empty-space table", span("the frame's stage assembly"), "host")
        add("cells", "the cells' own stage (formula kind): patches, tau, operator (with the channels)", own_stage if own_stage is not None else span("the frame's stage builder"), "host")
        add("lamp", "lamp end", span("the frame's stage lamp end"), "host")
        add("maps", "read maps", span("the frame's stage read maps"), "host")
        def finer(stage):
            v = [float(x) / 1000 for x in re.findall(r"STAGE_TIMES stage=%s calls=\d+ total_ms=([\d.]+)" % re.escape(stage), text)]
            return sum(v) if v else None
        add("kept", "kept relation", span("the frame's stage kept relation"), "host")
        add("loop", "loop", max(x for x in (span("the frame's stage loop"), finer("loop")) if x is not None) if span("the frame's stage loop") is not None else finer("loop"), "host")
        add("correction", "correction", max(x for x in (span("the frame's stage correction"), finer("correction")) if x is not None) if span("the frame's stage correction") is not None else finer("correction"), "host")
        add("differences", "differences, then the frame's end", span("the frame's stage differences"), "host")
        add("prep", "the Reader's preparation and the gather's build", (span("read_scene: the reader's inputs and options") or 0.0) + (span("the read: the gather's build") or 0.0), "host")
        add("read", "the read", span("the read: the picture"), "host")
        add("files", "the picture's files", span("the files"), "host")
        if wall is not None:
            add("other", "other (the process's start, waits, its exit)", float(wall) - sum(r[2] or 0.0 for r in rows), "host")
    # the second process: read_gpu
    overlapped = False
    if read_log:
        m0 = re.search(r"LAUNCH_CLOCK ([\d.]+)", open(read_log, errors="replace").read())
        overlapped = bool(m0 and t1 is not None and float(m0.group(1)) < t1)
    if not overlapped and stamped and scope and exit_row is not None:
        add("exit", "the process's exit (the driver's teardown of the card)", exit_row, "host")
    if read_log:
        rt = open(read_log, errors="replace").read()
        r_launch = None
        m = re.search(r"LAUNCH_CLOCK ([\d.]+)", rt)
        if m:
            r_launch = float(m.group(1))
        w = re.search(r"wall: loading ([\d.]+) s, preparation ([\d.]+) s, the read ([\d.]+) s, the picture to the host ([\d.]+) s \(the whole ([\d.]+) s", rt)
        lap = re.search(r"loading laps: the process to the container ([\d.]+) s", rt)
        ref = c_ready if overlapped else t1
        if ref is not None and r_launch is not None:
            add("r_launch", "read_gpu: its launch once the container is ready" + (" (beside the first process's teardown)" if overlapped else " (the card slot, ulimit, exec)"), r_launch - ref, "host")
        if w:
            start = float(lap.group(1)) if lap else 0.0
            loading, prepare, read, down, whole = (float(w.group(k)) for k in range(1, 6))
            add("r_start", "read_gpu: the process's start to the container (context, kernels' code)", start, "device")
            add("r_load", "read_gpu: the container loaded (file, upload, structures)", loading, "device")
            add("r_prepare", "read_gpu: the read's preparation", prepare, "device")
            add("r_read", "read_gpu: the read (Flight, lowest)", read, "device")
            add("r_down", "read_gpu: the picture to the host", down, "device")
            if r1 is not None and r_launch is not None:
                add("r_other", "read_gpu: other (its file's end seen, its exit)", (r1 - r_launch) - start - whole, "host")
            if overlapped and r1 is not None:
                add("teardown", "waiting for the first process's teardown (what its overlap with the read left)", max(0.0, t1 - r1), "host")
    if png_s:
        add("png", "the picture as a PNG", float(png_s), "host")
    return rows

def show(rows, wall=None):
    w = max(len(r[1]) for r in rows)
    print("%-*s  %9s  %s" % (w, "stage", "wall (s)", "where"))
    total = 0.0
    for key, label, sec, where in rows:
        total += sec or 0.0
        print("%-*s  %9s  %s" % (w, label, "-" if sec is None else "%.2f" % sec, where))
    print("%-*s  %9.2f" % (w, "the rows added", total))
    if wall is not None:
        print("%-*s  %9.2f" % (w, "the command's wall", wall))

if __name__ == "__main__":
    pos, opt = parse_opts(sys.argv[1:])
    t0 = float(opt["--t0"]) if opt["--t0"] else None
    t1 = float(opt["--t1"]) if opt["--t1"] else None
    r0 = float(opt["--r0"]) if opt["--r0"] else None
    r1 = float(opt["--r1"]) if opt["--r1"] else None
    end = r1 if r1 is not None else t1
    end = max(x for x in (r1, t1) if x is not None) if (r1 is not None or t1 is not None) else None
    wall = float(opt["--wall"]) if opt["--wall"] else (end + float(opt["--png-s"]) - t0 if end is not None and t0 is not None else None)
    rows = rows_of(pos[0], t0, t1, float(opt["--png-s"]), opt["--read-log"], r0, r1, opt["--wall"], opt["--lamp"] == "1")
    show(rows, wall)
