"""profile_lib.py: reads an Nsight Systems export (sqlite) of one run of read_gpu (the profiling build, whose raygen launches are named ranges) into a list of kernel
launches with the host's calls, and names kernels in one way for every file of the profile's summary. Used by profile_ncu.py and profile_summary.py."""
import bisect
import re
import sqlite3

WAIT_CALLS = ("cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize", "cudaMemcpy", "cuStreamSynchronize", "cuMemcpyDtoH", "cuMemcpyDtoHAsync",
              "cuCtxSynchronize", "cudaMemcpyAsync", "cudaMemset")


def function_name(demangled):
    """The kernel's function name without namespaces, template and parameters ("bcu::<unnamed>::clip_small_kernel(...)" gives clip_small_kernel)."""
    s = demangled
    if s.startswith("void "):
        s = s[5:]
    depth = 0
    cut = len(s)
    for i, c in enumerate(s):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            cut = i
            break
    head = s[:cut]
    # the part before the last top-level "::", and the template arguments of the name
    depth = 0
    last = 0
    for i, c in enumerate(head):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == ":" and depth == 0 and head[i - 1:i + 1] == "::":
            last = i + 1
    name = head[last:]
    base = name.split("<")[0]
    return base.strip()


def kernel_label(demangled):
    """The name a reader sees: the function and, where the kernel is a template, its arguments as numbers (read_kernel<2,1>)."""
    base = function_name(demangled)
    s = demangled[5:] if demangled.startswith("void ") else demangled
    at = s.find(base + "<")
    if at < 0:
        return base
    depth = 0
    for j in range(at + len(base), len(s)):
        if s[j] == "<":
            depth += 1
        elif s[j] == ">":
            depth -= 1
            if depth == 0:
                args = s[at + len(base) + 1:j]
                break
    else:
        return base
    args = re.sub(r"\((int|bool|unsigned int|unsigned long|long|unsigned)\)", "", args)
    if len(args) > 40 or "::" in args:
        return base
    return base + "<" + args.replace(" ", "") + ">"


class Run:
    """The kernels of one nsys run, in launch order, with their launch's host call and the raygen range it was launched in."""

    def __init__(self, path):
        db = sqlite3.connect(path)
        names = dict(db.execute("select id, value from StringIds"))
        self.names = names
        rows = db.execute("select start, end, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread, localMemoryPerThread, staticSharedMemory, dynamicSharedMemory, "
                          "correlationId, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by correlationId").fetchall()
        calls = {}
        for start, end, name_id, tid, corr in db.execute("select start, end, nameId, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"):
            calls[corr] = (start, end, names.get(name_id, ""), tid)
        ranges = []
        try:
            for start, end, text, text_id, tid, width in db.execute("select start, end, text, textId, globalTid, uint64Value from NVTX_EVENTS where end is not null"):
                t = text if text else names.get(text_id, "")
                if t and t.startswith("raygen"):
                    ranges.append((tid, start, end, (t, width)))
        except sqlite3.Error:
            pass
        by_tid = {}
        for tid, s, e, t in sorted(ranges, key=lambda r: r[1]):
            by_tid.setdefault(tid, []).append((s, e, t))
        self.kernels = []
        for r in rows:
            start, end, name_id, gx, gy, gz, bx, by, bz, regs, local, sh_static, sh_dyn, corr, stream = r
            demangled = names.get(name_id, str(name_id))
            call = calls.get(corr)
            ray = None
            width = None
            if demangled == "NVIDIA internal":
                label = "optix internal (no raygen)"
                fn = "optixLaunch"
                if call:
                    for s, e, t in by_tid.get(call[3], []):
                        if s <= call[0] <= e:
                            ray, width = t
                            break
                if ray:
                    label = ray
            else:
                fn = function_name(demangled)
                label = kernel_label(demangled)
            self.kernels.append({"start": start, "end": end, "dur": end - start, "name": demangled, "fn": fn, "label": label, "ray": ray,
                                 "grid": (gx, gy, gz), "block": (bx, by, bz), "threads": width if width else gx * gy * gz * bx * by * bz, "regs": regs, "local": local, "corr": corr,
                                 "call": call})
        self.kernels.sort(key=lambda k: k["start"])
        self.db = db
        self.waits = []
        for start, end, name_id, tid in db.execute("select start, end, nameId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
            name = names.get(name_id, "").split("_v")[0]
            if name in WAIT_CALLS or name.startswith("cudaStreamSynchronize") or name.startswith("cudaMemcpy"):
                self.waits.append((start, end, name))
        self.waits.sort()
        self.copies = []
        for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "copy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
            try:
                for start, end, nbytes in db.execute("select start, end, bytes from %s" % table):
                    self.copies.append((start, end, kind, nbytes))
            except sqlite3.Error:
                pass
        self.copies.sort()

    def frame_start(self):
        """The first launch of the read: the program's first step (take_kernel). The launches before it are the preparation (the structures, the distance levels, the buffers, the first hits and the camera's list)."""
        for i, k in enumerate(self.kernels):
            if k["fn"] == "take_kernel":
                return i
        return 0

    def startup_gap(self, frame):
        """The idle time before the first launch of the first-hits raygen, where the tracer makes the first OptiX launch take long (a one-time cost of the traced run, not of the read): (start, end) or None."""
        for i, k in enumerate(frame):
            if k["ray"] == "raygen first hits":
                before = max((x["end"] for x in frame[:i]), default=k["start"])
                if k["start"] - before > 5e6:
                    return (before, k["start"])
                return None
        return None

    def frame(self):
        """The kernels of the frame (from the first launch of the distance levels to the last launch) and the launches before it."""
        i = self.frame_start()
        return self.kernels[:i], self.kernels[i:]


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def busy_and_gaps(kernels):
    """(window start, window end, merged busy spans, the gaps between them)."""
    first = min(k["start"] for k in kernels)
    last = max(k["end"] for k in kernels)
    busy = merge([(k["start"], k["end"]) for k in kernels])
    gaps = [(busy[i][1], busy[i + 1][0]) for i in range(len(busy) - 1)]
    return first, last, busy, gaps


def sampler(path):
    """The hardware sampler's rows of an nsys export: (names, {timestamp: {metric name: value}}, sorted timestamps), or None where the file has none."""
    db = sqlite3.connect(path)
    try:
        names = dict(db.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS"))
        rows = {}
        for t, m, v in db.execute("select timestamp, metricId, value from GPU_METRICS"):
            rows.setdefault(t, {})[names[m]] = v
    except sqlite3.Error:
        return None
    return names, rows, sorted(rows)
