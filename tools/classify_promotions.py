#!/usr/bin/env python3
"""Classifies the -Wdouble-promotion warnings of a build log: those inside a call of a text output function and the rest.

usage: classify_promotions.py BUILD.log
A warning is text output when a call that encloses it is of the printf family (or the program's `text` formatter). The rest is printed, one line each.
"""
import re
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from check_precision import code_of  # noqa: E402

WARN = re.compile(r"^(\S+?):(\d+):(\d+): warning: implicit conversion from .* to .*\[-Wdouble-promotion\]")
TEXT = re.compile(r"printf|snprintf|fprintf|sprintf|^text$|std::to_string")


def enclosing_calls(path, line, col):
    """The names of the calls whose argument lists contain the position, innermost first."""
    try:
        text = code_of(open(path).read())
    except OSError:
        return []
    lines = text.split("\n")
    at = sum(len(l) + 1 for l in lines[:line - 1]) + col - 1
    names, depth, i = [], 0, at
    while i > 0:
        i -= 1
        c = text[i]
        if c in ";{}" and depth == 0:
            break
        if c == ")":
            depth += 1
        elif c == "(":
            if depth == 0:
                j = i
                while j > 0 and (text[j - 1].isalnum() or text[j - 1] in "_:"):
                    j -= 1
                names.append(text[j:i])
            else:
                depth -= 1
    return names


def main():
    seen, text, other = set(), 0, []
    for entry in open(sys.argv[1], errors="replace"):
        m = WARN.match(entry)
        if not m or (m.group(1), m.group(2), m.group(3)) in seen:
            continue
        seen.add((m.group(1), m.group(2), m.group(3)))
        calls = enclosing_calls(m.group(1), int(m.group(2)), int(m.group(3)))
        if any(TEXT.search(c) for c in calls):
            text += 1
        else:
            other.append("%s:%s:%s in %s" % (m.group(1).split("cpp/")[-1], m.group(2), m.group(3), ",".join(calls) or "?"))
    print("promotions: %d in text output, %d other" % (text, len(other)))
    for o in other:
        print("  other:", o)


main()
