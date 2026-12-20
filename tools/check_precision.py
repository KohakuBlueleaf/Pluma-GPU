#!/usr/bin/env python3
"""Fails when single precision is not the highest precision of our sources.

usage: check_precision.py FILE_OR_DIR ... [--ptx FILE.ptx ...]
A source (.cpp .hpp .h .cu .cuh) must hold no `double`, no `long double` and no real literal without the suffix f,
outside comments and strings; a path that gives no source (and no PTX) fails; a PTX file must hold no f64 instruction. The pinned program in reference/ is not scanned.
"""
import pathlib
import re
import sys

SOURCE = {".cpp", ".hpp", ".h", ".cu", ".cuh"}
LITERAL = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
WORD = re.compile(r"\b(?:long\s+double|double)\b")


def code_of(text):
    """The text with comments and the insides of strings and character literals blanked, lines kept."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
        elif c == 'R' and text.startswith('R"', i):
            m = re.match(r'R"([^(\s]*)\(', text[i:])
            if m:
                end = text.find(")" + m.group(1) + '"', i)
                end = n if end < 0 else end + len(m.group(1)) + 2
                out.append("".join(ch if ch == "\n" else " " for ch in text[i:end]))
                i = end
            else:
                out.append(c)
                i += 1
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * max(0, j - i - 1) + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def main():
    args = sys.argv[1:]
    ptx = []
    if "--ptx" in args:
        k = args.index("--ptx")
        ptx = args[k + 1:]
        args = args[:k]
    files = []
    for a in args:
        p = pathlib.Path(a)
        if not p.exists():
            sys.exit("check_precision: %s does not exist" % a)
        files += [f for f in sorted(p.rglob("*")) if f.suffix in SOURCE] if p.is_dir() else [p]
    if not files and not ptx:
        sys.exit("check_precision: no source and no PTX file named: nothing was checked")
    bad = 0
    for f in files:
        for n, line in enumerate(code_of(f.read_text()).splitlines(), 1):
            for m in WORD.finditer(line):
                print("%s:%d: %s" % (f, n, m.group(0)))
                bad += 1
            for m in LITERAL.finditer(line):
                print("%s:%d: real literal without f: %s" % (f, n, m.group(0)))
                bad += 1
    for f in ptx:
        for n, line in enumerate(open(f), 1):
            if re.search(r"\.f64\b", line):
                print("%s:%d: f64 instruction: %s" % (f, n, line.strip()))
                bad += 1
    if bad:
        sys.exit("single precision is the highest precision: %d place(s) above it" % bad)
    print("precision: %d sources, %d ptx, none above single" % (len(files), len(ptx)))


if __name__ == "__main__":
    main()
