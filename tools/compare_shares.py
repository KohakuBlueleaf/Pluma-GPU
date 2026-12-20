#!/usr/bin/env python3
"""compare_shares.py A.bin B.bin: the per-job shares of the ramp's own-shadow stage of two builds (written under BCU_DUMP_SHARES: blocks of n, n keys, n shares),
matched by key, a repeated key one to one (sorted by key, then share; the n-th of each): how many jobs, the repeated keys and the truly unmatched jobs apart,
the mean and the largest difference, the quantiles, and the jobs above 1e-3."""
import sys

import numpy as np


def load(path):
    data = open(path, "rb").read()
    keys, shares, at = [], [], 0
    while at < len(data):
        n = int(np.frombuffer(data, dtype=np.int32, count=1, offset=at)[0])
        at += 4
        keys.append(np.frombuffer(data, dtype=np.uint64, count=n, offset=at))
        at += 8 * n
        shares.append(np.frombuffer(data, dtype=np.float32, count=n, offset=at))
        at += 4 * n
    keys, shares = np.concatenate(keys), np.concatenate(shares)
    order = np.lexsort((shares, keys))  # by key, then share: a repeated key's jobs are paired in the order of their shares
    return keys[order], shares[order]


def numbered(keys):
    """(key, n) of each job: n counts the jobs of the same key (the keys are sorted), so a repeated key is matched one to one."""
    first = np.r_[True, keys[1:] != keys[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(keys)), 0))
    out = np.empty(len(keys), dtype=[("key", np.uint64), ("n", np.uint32)])
    out["key"], out["n"] = keys, np.arange(len(keys)) - start
    return out


def repeats(keys):
    """The keys that occur twice or more and the jobs they hold."""
    _, count = np.unique(keys, return_counts=True)
    return int((count > 1).sum()), int(count[count > 1].sum())


def main():
    ka, sa = load(sys.argv[1])
    kb, sb = load(sys.argv[2])
    common, ia, ib = np.intersect1d(numbered(ka), numbered(kb), return_indices=True)
    d = np.abs(sa[ia] - sb[ib])
    ra, rb = repeats(ka), repeats(kb)
    print("jobs %d and %d, matched one to one %d, truly unmatched: only in the first %d, only in the second %d" % (len(ka), len(kb), len(common), len(ka) - len(common), len(kb) - len(common)))
    print("repeated keys (keys, jobs in them): first %d, %d; second %d, %d" % (ra[0], ra[1], rb[0], rb[1]))
    print("difference of the share: mean %.3e, 99%% %.3e, 99.9%% %.3e, largest %.3e; jobs above 1e-3: %d, above 1e-5: %d" % (
        d.mean(), np.quantile(d, 0.99), np.quantile(d, 0.999), d.max(), (d > 1e-3).sum(), (d > 1e-5).sum()))
    worst = np.argsort(d)[::-1][:5]
    for w in worst:
        print("  key %d (%d): %.8f against %.8f" % (common["key"][w], common["n"][w], sa[ia[w]], sb[ib[w]]))


main()
