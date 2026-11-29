#!/usr/bin/env python3
"""Small replays for the enclave's event and trace runs: state and event files in OUT, one per name, from test_events.py's streams.
Usage: make_small.py OUT"""
import os
import sys
import sim_state
import test_events as te

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
want = {"zipf_a": 40, "deletes": 60, "shift": 20, "split3": 30}
for rule in ("cohort", "lockstep"):
    for name, seed, n, rec, s, alpha, cap, epochs, ds, *more in te.REPLAYS:
        if name in want:
            st = te.stream_of(seed, n, rec, s, ds)
            tag = name if rule == "cohort" else "l_" + name
            info, res, ev = sim_state.run(st, n, alpha, cap, epochs, f"{out}/{tag}.state", f"{out}/{tag}.ev", m=want[name], split=more[0] if more else 1, rule=rule)
            print(tag, info, len(ev))
