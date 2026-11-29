#!/usr/bin/env python3
"""Reading and splitting host traces (H3B_TRACE builds), shared by the whole-read trace checkers.

A trace file holds query records: a header of four uint32 (query index, tag, a, entry count) and then one uint64 per host
node access, tree id << 40 | read 0 / write 1 << 32 | BFS node index. Every Circuit ORAM access on a tree of depth D touches
six paths of D + 1 nodes: the access path and its write-back, then the left and the right eviction path, read and written.
"""
import math
import sys
from collections import defaultdict

import numpy as np


def read(path):
    raw = open(path, "rb").read()
    off, out = 0, []
    while off < len(raw):
        i, tag, sg, cnt = (int(v) for v in np.frombuffer(raw, np.uint32, 4, off))
        off += 16
        out.append((i, tag, sg, np.frombuffer(raw, np.uint64, cnt, off).copy()))
        off += 8 * cnt
    return out


def split(e):
    return ((e >> np.uint64(40)).astype(np.int64), ((e >> np.uint64(32)) & np.uint64(0xFF)).astype(np.int64),
            (e & np.uint64(0xFFFFFFFF)).astype(np.int64))


def depth(n):
    return np.floor(np.log2(n + 1)).astype(np.int64)


def bitrev(c, D):
    r = 0
    for _ in range(D):
        r, c = (r << 1) | (c & 1), c >> 1
    return r


def ks2(a, b):
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b))))


def ks_crit(alpha, n, m=None):
    c = math.sqrt(-0.5 * math.log(alpha / 2))
    return c * math.sqrt((n + m) / (n * m)) if m else c / math.sqrt(n)
