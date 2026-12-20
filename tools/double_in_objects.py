#!/usr/bin/env python3
"""Lists the functions of object files that hold double-precision SSE instructions, with the instructions.

usage: double_in_objects.py OBJECT.o ...
"""
import re
import subprocess
import sys

DOUBLE = re.compile(r"\b(addsd|subsd|mulsd|divsd|sqrtsd|minsd|maxsd|comisd|ucomisd|cvtsd2ss|cvtss2sd|cvtsi2sd|cvttsd2si|andpd|xorpd|movsd|unpcklpd|cvtdq2pd)\b")
FUNCTION = re.compile(r"^[0-9a-f]+ <(.+)>:$")


def main():
    for path in sys.argv[1:]:
        out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-C", path], capture_output=True, text=True).stdout
        current, found = None, {}
        for line in out.splitlines():
            m = FUNCTION.match(line)
            if m:
                current = m.group(1)
            elif current and DOUBLE.search(line):
                found.setdefault(current, []).append(DOUBLE.search(line).group(1))
        for name, ops in found.items():
            counts = {}
            for o in ops:
                counts[o] = counts.get(o, 0) + 1
            print("%s: %s: %s" % (path.split("/")[-1], name[:150], " ".join("%s=%d" % kv for kv in sorted(counts.items()))))


main()
