#!/usr/bin/env python3
"""The built path follows the simulator's event sequence on small replays. For each replay the simulator (sim_events.py, with marked hooks)
writes a state and an event log; the build replays the same updates and writes its own log; the
two must be equal line by line. Each replay also runs the ecalls out of order, and every one must be refused.

The event log holds, per boundary: R's occupancy, catch-up moves, each pass, each group (cohort, destination, kind, widths, pending,
remainder, R after it), window companions and good and stale pops in order, the stale count of a walk, moves and directory rewrites.

Usage: python3 test_events.py native     builds native.cpp with clang++ ($CXX if set) and replays
"""
import collections
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_state

# name, seed, entities, records, zipf s, alpha, C, epochs, delete share of the replay
REPLAYS = [
    ("zipf_a", 1, 3000, 60000, 1.05, 5, 200, 100, 0.0),
    ("zipf_b", 2, 800, 40000, 0.9, 5, 50, 200, 0.0),
    ("tight", 3, 400, 30000, 1.2, 4, 10, 300, 0.0),
    ("flat", 4, 2000, 40000, 0.4, 8, 100, 80, 0.0),
    ("deletes", 5, 1500, 40000, 1.0, 5, 100, 120, 0.2),
    ("passes", 6, 300, 60000, 1.3, 3, 5, 10, 0.0),
    ("passes2", 7, 200, 80000, 1.5, 2, 0, 6, 0.05),
    ("split3", 8, 2000, 60000, 1.1, 4, 300, 60, 0.0, 3),
    ("shift", 9, 1000, 80000, 1.3, 3, 20, 20, -1),
]


def stream_of(seed, n, records, s, delete_share):
    rng = random.Random(seed)
    w = [1.0 / (i + 1) ** s for i in range(n)]
    ids = list(range(n))
    rng.shuffle(ids)
    st = rng.choices(ids, w, k=records)
    if delete_share < 0:                              # the replay's heavy entities are new, so they outgrow a width in one epoch
        delete_share = 0
        rng.shuffle(ids)
        st[len(st) // 2:] = rng.choices(ids, w, k=len(st) - len(st) // 2)
    if delete_share:                                  # deletes only in the replay half, of (e, q) already inserted, sometimes repeated
        half = len(st) // 2
        sz = collections.Counter(st[:half])
        out = st[:half]
        for e in st[half:]:
            if rng.random() < delete_share:
                d = rng.choice(st[:half])
                if sz[d]:
                    out.append(-1 - ((d << 20) | rng.randrange(sz[d])))
            sz[e] += 1
            out.append(e)
        st = out[:2 * half]                           # fit() takes the first half as history, so the replay must be exactly as long
    return st


def covered(ev):
    c = collections.Counter()
    for i, x in enumerate(ev):
        if x[0] == "N" and ev[i - 1][0] == "G" and x[1] != ev[i - 1][7]:
            c["N_binds"] += 1                         # the records-only count differs from all members here
        c[x[0]] += 1
        if x[0] == "G":
            c["G" + str(x[3])] += 1
            if x[1] == x[2]:
                c["whole"] += 1
        if x[0] == "W":
            c["walk_stale"] += x[1]
        if x[0] == "P" and x[1] > 0:
            c["extra_pass"] += 1
    return c


def first_diff(a, b):
    la, lb = open(a).read().split("\n"), open(b).read().split("\n")
    for i in range(max(len(la), len(lb))):
        x = la[i] if i < len(la) else "<end>"
        y = lb[i] if i < len(lb) else "<end>"
        if x != y:
            return i + 1, x, y
    return None


def build(out, flags):
    cmd = [os.environ.get("CXX", "clang++"), "-std=c++17", "-O2", "-DF_NATIVE", "-DF_FMAX=40000u", "-DF_WMAX=120000u", "-DF_CMAX=4000u", "-DF_MVMAX=40000u", "-DF_STAGE=32768u",
           "-DF_LEAF=64u", "-I" + os.path.join(HERE, "..", "enclave", "Enclave"), "-I" + os.path.join(HERE, "..", "enclave", "App")] + flags + ["-o", out, os.path.join(HERE, "native.cpp")]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)


def main():
    tmp = tempfile.mkdtemp()
    honest = os.path.join(tmp, "native")
    build(honest, [])
    ok = True
    total = collections.Counter()
    phase_ok = 0
    runs = [(rule, r) for rule in ("lockstep", "cohort") for r in REPLAYS]
    for rule, (name, seed, n, rec, s, alpha, cap, epochs, ds, *more) in runs:
        st = stream_of(seed, n, rec, s, ds)
        name = rule[:4] + "_" + name
        spath, epath = os.path.join(tmp, name + ".state"), os.path.join(tmp, name + ".ev")
        info, res, ev = sim_state.run(st, n, alpha, cap, epochs, spath, epath, split=more[0] if more else 1, rule=rule)
        total["new_top"] += res["stats"].get("new_top", 0)
        c = covered(ev)
        total.update(c)
        for S in (1, 7):
            out = os.path.join(tmp, f"{name}_{S}.ev")
            r = subprocess.run([honest, spath, str(S), out], capture_output=True, text=True)
            d = first_diff(epath, out) if r.returncode == 0 else ("rc", r.returncode, r.stderr[:200] + r.stdout[:200])
            good = d is None and r.returncode == 0
            ok &= good
            print(f"{name} S={S}: {'equal' if good else 'DIFFER'}; {sum(1 for _ in open(epath))} events; {r.stdout.strip()[:150]}" + ("" if good else f" first difference {d}"))
        # the phase order: every out-of-order ecall refused
        for S in (1, 7):
            r = subprocess.run([honest, spath, str(S), "--phase"], capture_output=True, text=True)
            ok &= r.returncode == 0 and "PHASE_TEST PASS" in r.stdout
            phase_ok += r.returncode == 0
            if r.returncode:
                print(f"{name} S={S}: phase test {r.returncode} {r.stdout[:200]} {r.stderr[:200]}")
    print("events covered over all replays:", {k: total[k] for k in sorted(total)})
    ok &= phase_ok == 2 * len(runs)
    print(f"phase test passed on {phase_ok} of {2 * len(runs)}")
    need = ("G0", "G1", "G2", "whole", "X", "Y", "S", "C", "M", "D", "extra_pass", "walk_stale", "new_top", "N_binds", "Z")
    miss = [k for k in need if not total[k]]
    if miss:
        print("NOT COVERED:", miss)
        ok = False
    print("EVENT_TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
