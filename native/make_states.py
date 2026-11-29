#!/usr/bin/env python3
"""State files on Amazon users. Caches the time-ordered stream, then runs sim_events at each (C, b), writing the state at
epoch b, the next m epochs of updates and their event log. With "full C" it runs the whole replay with no hooks' output and prints
its statistics line.
Usage: make_states.py STREAMDIR Books.csv.gz OUTDIR RULE:C:b:m ...   |   make_states.py STREAMDIR Books.csv.gz full C"""
import array
import json
import os
import sys

import sim_events as se
import sim_state


def stream_of(sd, gz):
    os.makedirs(sd, exist_ok=True)
    p, q = os.path.join(sd, "users.u32"), os.path.join(sd, "users.json")
    if os.path.exists(p):
        a = array.array("I")
        with open(p, "rb") as f:
            a.fromfile(f, os.path.getsize(p) // 4)
        return a.tolist(), json.load(open(q))["n"]
    st, n = se.load("amazon", gz, "user")
    with open(p, "wb") as f:
        array.array("I", st).tofile(f)
    json.dump({"n": n}, open(q, "w"))
    return st, n


def main():
    st, n = stream_of(sys.argv[1], sys.argv[2])
    if sys.argv[3] == "full":
        print(se.simulate(st, n, "ladder", 100, int(sys.argv[4]), 2000, attack=10, rule="cohort", split=1, catch="first", companions="recent10", stacks=1), flush=True)
        return
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    for spec in sys.argv[4:]:
        rule, C, b, m = spec.split(":")
        C, b, m = int(C), int(b), int(m)
        tag = "l" if rule == "lockstep" else "u"
        sp = os.path.join(out, f"{tag}_{C}_{b}.state")
        ep = os.path.join(out, f"{tag}_{C}_{b}.ev")
        info, res, ev = sim_state.run(st, n, 100, C, 2000, sp, ep, b=b, m=m, rule=rule)
        print(spec, info, {k: v for k, v in res["stats"].items() if k in ("forced", "promote")}, "events", len(ev), flush=True)


if __name__ == "__main__":
    main()
