#!/usr/bin/env python3
"""Writes the section table of docs/format.md from the `meta.spec` section of containers.

usage: make_format_doc.py DOC.md CONTAINER.bcu [CONTAINER.bcu ...]
The text between the markers <!-- sections begin --> and <!-- sections end --> of DOC.md is replaced; a section that
several containers hold is listed once (they must agree).
"""
import struct
import sys


def read_spec(path):
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 12)[0]
    table = struct.unpack_from("<Q", data, 16)[0]
    entries = {}
    for i in range(n):
        raw = data[table + i * 128: table + (i + 1) * 128]
        name = raw[:64].split(b"\0")[0].decode()
        offset, size = struct.unpack_from("<QQ", raw, 80)
        entries[name] = (offset, size)
    off, size = entries["meta.spec"]
    rows = {}
    order = []
    for line in data[off:off + size].decode().splitlines():
        f = line.split("\t")
        rows[f[0]] = f
        order.append(f[0])
    return rows, order


def main():
    doc, *files = sys.argv[1:]
    merged, order = {}, []
    for path in files:
        rows, names = read_spec(path)
        for name in names:
            if name in merged and merged[name] != rows[name]:
                sys.exit("section %s is documented differently in %s" % (name, path))
            if name not in merged:
                merged[name] = rows[name]
                order.append(name)
    out = ["| section | type | columns | rows | meaning | unit | frame | reference | CPU source |", "|---|---|---|---|---|---|---|---|---|"]
    for name in order:
        f = merged[name]
        ref = f[7]
        if ref != "none":
            ref += " " + f[8] + (" of " + f[9] if f[9] else "")
        cells = [name, f[1], f[2], f[3], f[4], f[5] or "1", f[6] or "-", ref if ref != "none" else "", f[10]]
        out.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    text = open(doc).read()
    begin, end = "<!-- sections begin -->", "<!-- sections end -->"
    i, j = text.index(begin) + len(begin), text.index(end)
    open(doc, "w").write(text[:i] + "\n" + "\n".join(out) + "\n" + text[j:])
    print("%d sections written to %s" % (len(order), doc))


main()
