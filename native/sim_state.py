#!/usr/bin/env python3
"""Runs sim_events.simulate on a stream, writes the state at the start of epoch b in the form ecall_f_* loads, the updates
of the next m epochs, and the event log of those epochs. An update is (entity, q); q = 0xFFFFFFFF for an insert.
Layout: 16 u32 header (magic, nU, ncoh, ntops, k, N, C, alpha, split, nR, nwin, nupd, bump, nlist, 0, 0), then arrays as main
reads them in native.cpp. Run starts are assigned in entity order; the bump pointer starts after them."""
import array
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_events as se

NOQ = 0xFFFFFFFF


def write_state(path, s, m, updates_q=None):
    """s: the dump dictionary at epoch k. m epochs of updates follow it."""
    k, N, half, tops, size, phys, key, members, gtop, stack, last, label = (s[x] for x in ("k", "step", "half", "tops", "size", "phys", "key", "members", "gtop", "stack", "last", "label"))
    n = s["n_ent"]
    live = sorted((g for g in members if members[g]), key=lambda g: label[g])
    dense = {g: i for i, g in enumerate(live)}
    start, p, bump = [0] * n, [0] * n, 0
    Rrows = []
    for e in range(n):
        p[e] = phys[e] if size[e] > 0 else tops[0]
        start[e] = bump
        bump += p[e]
        for q in range(p[e], size[e]):
            Rrows.append((e, q, dense[key[e]], p[e]))
    assert len(Rrows) == s["region"], (len(Rrows), s["region"])
    win = sorted((e for e, kk in last.items() if k - kk < s["window"]))
    stream = s["stream"][half + k * N: half + (k + m) * N]
    upd = array.array("I")
    for x in stream:
        if x >= 0:
            upd.extend((x, NOQ))
        else:
            upd.extend((-1 - x >> 20, (-1 - x) & 0xFFFFF))   # a delete: entity << 20 | q
    lists = array.array("I")
    for g in live:
        lists.extend(stack[g] if stack is not None else sorted(members[g]))
    head = [0x4A334646, n, len(live), len(tops), k, N, s["cap"], s["alpha"], s["split"], len(Rrows), len(win), len(stream), bump, len(lists), 1 if s["rule"] == "lockstep" else 0, 0]
    with open(path, "wb") as f:
        array.array("I", head).tofile(f)
        array.array("I", tops).tofile(f)
        array.array("I", start).tofile(f)
        array.array("I", p).tofile(f)
        array.array("I", [gtop[key[e]] for e in range(n)]).tofile(f)
        array.array("I", size).tofile(f)
        array.array("I", [dense[key[e]] for e in range(n)]).tofile(f)
        array.array("I", [gtop[g] for g in live]).tofile(f)
        array.array("I", [len(members[g]) for g in live]).tofile(f)
        array.array("I", [len(stack[g]) if stack is not None else len(members[g]) for g in live]).tofile(f)
        lists.tofile(f)
        w = array.array("I")
        for e in win:
            w.extend((e, size[e], dense[key[e]], last[e]))
        w.tofile(f)
        r = array.array("I")
        for row in Rrows:
            r.extend(row)
        r.tofile(f)
        upd.tofile(f)
    return dict(n=n, cohorts=len(live), bump=bump, region=len(Rrows), window=len(win), lists=len(lists))


def run(stream, n, alpha, cap, epochs, state_path, events_path, b=0, m=None, split=1, rule="cohort", count="active"):   # the built rule
    """Simulates through epoch b + m - 1 and writes the state at b, the events after b."""
    m = m if m is not None else epochs - b
    ev, info = [], {}

    def dump(s):
        info.update(write_state(state_path, s, m))

    lock = rule == "lockstep"                         # trial 13's two arms: i_rep_* and i_lock_*
    res = se.simulate(stream, n, "ladder", alpha, cap, epochs, rule=rule, split=split, catch="first", companions="table" if lock else "recent10", stacks=0 if lock else 1,
                      ev=ev, dump_at=b, dump_fn=dump, stop_after=b + m, count=count)
    assert ev.count(("U", b)) == 1
    ev = ev[ev.index(("U", b)):]
    with open(events_path, "w") as f:
        for x in ev:
            f.write(" ".join(str(v) for v in ((x[0],) + tuple(x[1:]))) + "\n")
    return info, res, ev
