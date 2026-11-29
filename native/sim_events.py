#!/usr/bin/env python3
"""Count rule (argument "count"): "all" (every member counts) or "active" (the records-only rule, ported from an earlier simulator's count "active"): only members with records count toward alpha when a cohort splits, moves whole or a forced flush
pads; companions are taken only among members with records; an empty member popped from a list goes back to its front. Two events
are new: ("N", remainder counted toward alpha) after each G, and ("Z", e) for each empty member popped and put back.

Physical runs. Each entity has a physical run of
p <= W blocks. A promoted entity that is pending moves to a new run of its new width; a forced extra only rewrites its
directory entry; a new entity gets a run of the bottom width; an entity whose size passes its run p but not its width
makes a catch-up move (read p, write W).

The catch rule (11th argument). "insert" (default): the catch-up move happens at the insert. "first" and
"last": the record goes to R and the run is enlarged at the next boundary, before ("first") or after ("last") the
promotion pass reads R's occupancy for the forced-flush rule.

Copy of a simulator of batched promotion, instrumented to count the ORAM block moves that promotion
implies under the base layout (each entity owns a run of w consecutive ids; a promotion to w' writes a new run). The standard stats must equal the original simulator's for the same arguments.

Event simulation of size classes with batched promotion, on a time-ordered public log.

The first half of the records (by time) is history: classes are fitted on it only. The second half is replayed in E
epochs of equal record count. Each entity has a class top w. A record that takes an entity above w goes to the
overflow region R and the entity becomes pending. At each epoch boundary, for each group (a history cohort under the
default rule "cohort", a size class under rule "class"):
  - its pending entities are promoted together, one class step up, if there are at least alpha of them and the
    group's remainder is empty or at least alpha (the split rule);
  - if at least alpha are pending and the remainder would be below alpha, the whole group is promoted (under rule
    "class", also whenever the remainder is below alpha);
  - if fewer than alpha are pending and R is over its capacity, the group is force-flushed: random non-pending members
    are added until the group has alpha (or the whole group goes), and they pad up early. Under rule "cohort" they
    are the first non-pending members in the cohort table's order, so every width is a function of the log alone.
With split = k > 1, a voluntary split waits until at least k * alpha are pending, so new cohorts start larger; a
forced flush is unchanged. Rule "class" is the first version; its attack run left entities in candidate sets of one, because one size
class mixes entities with different width histories.
Promoted records leave R. Queries are uniform over existing entities; the cost per query is the mean width plus
kappa times R's size, which must hold the peak occupancy, since every query scans R in full.

Usage: python3 simulate_promotion.py amazon|movielens <csv[.gz]> <kind user|item> <scheme ladder|bf|joint>
       <alpha> <R capacity> [epochs=200] [attack probes=0] [rule=cohort|lockstep|class] [split=1] [catch=insert|first|last] [companions=table|recentT] [stacks=0|1]

With attack probes Q > 0, the design's adversary (knows every entity's size history and which queries concern
the same entity) sees one entity queried at Q evenly spaced epochs. Its candidate set is the entities whose width at
all Q probes matches. Reported for this design (ours) and for a naive scheme that reclasses each entity as soon as it
grows past its top (naive), both on the same fitted classes.
Standard library only; imports the class constructions from price_growth.py.
"""
import csv
import gzip
import random
import sys
from collections import Counter, defaultdict
import heapq
from itertools import islice

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import price_growth as pg


def load(fmt, path, kind):
    opener = gzip.open if path.endswith(".gz") else open
    cols = ("user_id", "parent_asin", "timestamp") if fmt == "amazon" else ("userId", "movieId", "timestamp")
    ids, ent, ts = {}, [], []
    with opener(path, "rt", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        ce = h.index(cols[0] if kind == "user" else cols[1])
        ct = h.index(cols[2])
        for row in r:
            ent.append(ids.setdefault(row[ce], len(ids)))
            ts.append(int(float(row[ct])))
    order = sorted(range(len(ts)), key=ts.__getitem__)
    return [ent[i] for i in order], len(ids)


def fit(stream, n_ent, scheme, alpha, kappa):
    half = len(stream) // 2
    a = [0] * n_ent
    for e in stream[: int(0.8 * half)]:
        a[e] += 1
    b = list(a)
    for e in stream[int(0.8 * half): half]:
        b[e] += 1
    live = [n for n in b if n > 0]
    if scheme == "ladder":
        tops = pg.ladder_classes(live, alpha)
    elif scheme == "bf":
        tops = pg.bf_classes(live, alpha)
    else:
        tops = pg.joint_classes(a, b, alpha, kappa)[0]
    return tops, b, half


def simulate(stream, n_ent, scheme, alpha, cap, epochs=200, kappa=1 / 390, seed=1, attack=0, rule="cohort", split=1,
             catch="insert", companions="table", stacks=0, ev=None, dump_at=None, dump_fn=None, stop_after=None, count="all"):
    tops, size, half = fit(stream, n_ent, scheme, alpha, kappa)
    big = 1 << 62
    tops = sorted(set(tops)) + [big]                     # a sentinel class above everything

    def cover(n):
        return pg.width(n, tops)

    # A group is a set of entities that share one width. Under rule "class" the groups are the size classes, keyed by
    # width, and promoted entities merge into the class above. Under rule "cohort" the groups are history cohorts:
    # entities whose width has agreed at every boundary. A promoted part becomes a new cohort and never merges, and an
    # entity with no records yet belongs to the bottom cohort from the start.
    rng = random.Random(seed)
    key = [None] * n_ent
    members, gtop = defaultdict(set), {}
    for e, n in enumerate(size):
        if n > 0 or rule != "class":
            w = cover(n)
            key[e] = w
            members[w].add(e)
            gtop[w] = w
    fresh = iter(range(-1, -(1 << 40), -1))             # cohort keys for split-off parts; widths stay positive
    if rule == "lockstep":                              # as the original simulator
        for w in list(members):
            ms = sorted(members.pop(w), key=lambda e: (size[e], e))
            cuts = list(range(0, len(ms), alpha))
            if len(cuts) > 1 and len(ms) - cuts[-1] < alpha:
                cuts.pop()
            for i, c in enumerate(cuts):
                part = ms[c: cuts[i + 1] if i + 1 < len(cuts) else len(ms)]
                g = next(fresh)
                members[g] = set(part)
                gtop[g] = w
                for e in part:
                    key[e] = g
    label = {g: i for i, g in enumerate(sorted(members, key=lambda g: (g < 0, abs(g))))}   # creation order, as the tie rule reads it
    label_next = len(label)
    pending = defaultdict(set)
    region = 0
    act = Counter()                                    # members with records, per group
    for e in range(n_ent):
        if key[e] is not None and size[e] > 0:
            act[key[e]] += 1
    ACT = count == "active"
    stats = Counter()
    min_group = min(len(m) for m in members.values())
    stats["min_group_start"] = min_group
    if rule != "class" and min_group < alpha:
        raise SystemExit(f"initial classes hold {min_group} < alpha entities; the cohort guarantee needs at least alpha")
    width_sum, width_obs, peak = 0.0, 0, 0
    last, window = {}, int(companions[6:]) if companions.startswith("recent") else 0   
    # Trial 11: the cohort table as an immutable member list per cohort, popped from its end. A moved entity joins its new
    # cohort's list and stays stale on the old one; a pop that finds a stale entry costs one directory read.
    stack = {g: sorted(m) for g, m in members.items()} if stacks else None
    step = (len(stream) - half) // epochs              # the replay is this many whole epochs; under epochs updates at the end are left out
    probes = set(int(epochs * (q + 1) / (attack + 1)) for q in range(attack)) if attack else set()
    sig_ours, sig_naive, targets = defaultdict(tuple), defaultdict(tuple), None
    mv = []                                            # per boundary (entities moved, with records, sum w, sum w', flushed)
    phys = [gtop[key[e]] if size[e] > 0 else 0 for e in range(n_ent)]   # physical run per entity
    d = Counter()                                      # counters
    pb = []                                            # per boundary (pending moves, blocks moved, dir-only, region)
    held = set()                                       # entities whose catch-up records wait in R

    def enlarge():                                     # catch-up moves at a boundary
        nonlocal region
        for e in held:
            if size[e] > phys[e] and phys[e] < gtop[key[e]]:
                d["catch_moves"] += 1
                d["catch_blocks"] += phys[e] + gtop[key[e]]
                region -= min(size[e], gtop[key[e]]) - phys[e]
                phys[e] = gtop[key[e]]
        held.clear()
    new_w0 = 0                                         # blocks of first runs written for new entities
    for k in range(epochs):
        if dump_at == k:                               # the state at the start of epoch k
            dump_fn(dict(k=k, step=step, half=half, tops=[x for x in tops if x < big], size=size, phys=phys, key=key, members=members,
                         gtop=gtop, stack=stack, last=last, label=label, region=region, stream=stream, alpha=alpha, cap=cap,
                         window=window, split=split, n_ent=n_ent, rule=rule))
            label = {g: i for i, g in enumerate(sorted((g for g in members), key=lambda g: label[g]))}   # dense, as loaded
            label_next = len(label)
        if ev is not None and (dump_at is None or k >= dump_at):
            ev.append(("U", k))
        b_n = b_real = b_old = b_new = 0
        q_m = q_blk = q_dir = 0
        region_before = None
        for e in stream[half + k * step: half + (k + 1) * step]:
            if e < 0:                                  # a delete, -1 - (entity << 20 | q): it changes no size, width or cohort
                if window:
                    last[-1 - e >> 20] = k             # every update writes the buffer, so the window sees it
                continue
            if size[e] == 0:
                new_w0 += gtop[key[e]] if key[e] is not None else tops[0]
                phys[e] = tops[0]                      # a new entity's run has the bottom width
                d["first_blocks"] += tops[0]
                stats["new"] += 1
                if key[e] is None:
                    key[e] = tops[0]
                    members[tops[0]].add(e)
                    gtop[tops[0]] = tops[0]
                act[key[e]] += 1
            size[e] += 1
            if window:                                 
                last[e] = k
            if phys[e] < size[e] <= gtop[key[e]]:      # catch-up move inside the width
                if catch == "insert":
                    d["catch_moves"] += 1
                    d["catch_blocks"] += phys[e] + gtop[key[e]]
                    phys[e] = gtop[key[e]]
                else:                                  # the record waits in R
                    region += 1
                    held.add(e)
            if size[e] > gtop[key[e]]:
                region += 1
                pending[key[e]].add(e)
        peak = max(peak, region)
        region_before = region
        if ev is not None:
            ev.append(("B", k, region))
            for e in sorted(held):
                if size[e] > phys[e] and phys[e] < gtop[key[e]]:
                    ev.append(("C", e, phys[e], gtop[key[e]]))
        if catch == "first":
            enlarge()
        if ev is not None:
            ev.append(("A", region))
        pass_no = 0
        # Repair after an attack run: a boundary repeats its pass until R is at or under C, so R never exceeds C + N
        # (N updates per boundary). A pass that moved nothing ends it. Equal pending
        # counts go in creation order: initial cohorts by width, then split-off parts as made (fresh keys fall from -1).
        while True:
            if ev is not None:
                ev.append(("P", pass_no))
            pass_no += 1
            moved_any = False
            order = sorted(pending, key=lambda g: (-len(pending[g]), g < 0, abs(g))) if rule != "class" else sorted(pending)
            for g in order:
                p = pending[g]
                if not p:
                    continue
                m = members[g]
                rest = len(m) - len(p)
                rest_n = act[g] - len(p) if ACT else rest   # what counts toward alpha in the remainder
                group = None
                ev_x, ev_y, ev_s, ev_z = [], [], [], []   # window companions, good pops, stale pops, in order; empty pops
                kind = None
                if len(p) >= alpha * split and (rest == 0 or rest_n >= alpha):
                    group = set(p)
                    kind = 0
                    stats["promote"] += 1
                elif len(p) >= alpha and rest_n < alpha or (rule == "class" and rest < alpha):
                    group = set(m)                         # remainder would be too small: the whole group moves
                    kind = 1
                    stats["promote_whole"] += 1
                elif region > cap:
                    need = max(0, alpha - len(p))           # a part held back by split > 1 needs no padding
                    if rule == "class":
                        extra = rng.sample(sorted(m - p), need) if rest - need >= alpha else sorted(m - p)
                    elif rest_n - need < alpha:
                        extra = m - p
                    elif window:                           # as the original simulator
                        extra = heapq.nlargest(need, (e for e in m if e not in p and k - last.get(e, -window) < window and (size[e] > 0 or not ACT)),
                                               key=lambda e: (size[e], -e))
                        ev_x = list(extra)
                        taken = set(extra)
                        if stacks:                         # trial 11
                            d["ring_taken"] += len(extra)
                            st = stack[g]
                            aside = []                     # members without records, popped and put back
                            while len(extra) < need:
                                e = st.pop()
                                if key[e] == g and e not in p and e not in taken and (size[e] > 0 or not ACT):
                                    extra.append(e)
                                    ev_y.append(e)
                                    d["stack_taken"] += 1
                                else:
                                    d["stale_pops"] += 1
                                    if key[e] == g and ACT and size[e] == 0:
                                        aside.append(e)
                                        ev_z.append(e)
                                        d["empty_pops"] += 1
                                    else:
                                        ev_s.append(e)
                            if aside:
                                st[0:0] = aside
                        else:
                            extra += list(islice((e for e in m if e not in p and e not in taken and (size[e] > 0 or not ACT)), need - len(extra)))
                    else:                                  # the table's own order, a function of the log alone
                        extra = list(islice((e for e in m if e not in p and (size[e] > 0 or not ACT)), need))
                    group = set(p) | set(extra)
                    kind = 2
                    stats["forced"] += 1
                    stats["forced_extra_entities"] += len(group) - len(p)
                if group is None:
                    continue
                moved_any = True
                if rule == "lockstep" and len(group) < len(m):   # a cluster never splits
                    stats["lockstep_extra_entities"] += len(m) - len(group)
                    group = set(m)
                w = gtop[g]
                new_w = tops[tops.index(w) + 1]            # one class step; fast growers stay pending above it
                if new_w >= big:
                    new_w = 2 * w                          # beyond every class: a new top one doubling up
                    tops.insert(len(tops) - 1, new_w)
                    stats["new_top"] += 1
                if rule == "class":
                    dest = new_w
                else:
                    dest = g if len(group) == len(m) else next(fresh)
                if ev is not None or dest not in label:
                    if dest not in label:
                        label[dest] = label_next
                        label_next += 1
                ev_w = sum(1 for e in stack[g] if key[e] != g) if stacks and dest == g else 0
                if stacks:                                 # trial 11
                    if dest == g:                          # a whole cohort walks its stack; members are rewritten anyway
                        d["stale_pops"] += sum(1 for e in stack[g] if key[e] != g)
                    stack[dest] = sorted(group)
                moved_pending = {e for e in group if size[e] > new_w}
                region0 = region
                ev_m = [(e, phys[e]) for e in sorted(group) if size[e] > w]
                ev_d = [e for e in sorted(group) if size[e] <= w]
                for e in group:                            # pending entities move, the rest rewrite their entry
                    if size[e] > w:
                        if phys[e] < w:                    # its catch-up records in R leave with the move
                            region -= w - phys[e]
                            held.discard(e)
                        q_m += 1
                        q_blk += phys[e] + new_w
                        phys[e] = new_w
                    else:
                        q_dir += 1
                b_n += len(group)
                b_real += sum(1 for e in group if size[e] > 0)
                b_old += len(group) * w
                b_new += len(group) * new_w
                na = sum(1 for e in group if size[e] > 0)
                act[g] -= na
                act[dest] += na
                for e in group:
                    if size[e] > w:
                        region -= min(size[e], new_w) - w
                    members[g].discard(e)
                    key[e] = dest
                    members[dest].add(e)
                gtop[dest] = new_w
                if ev is not None:
                    ev.append(("G", label[g], label[dest], kind, w, new_w, len(p), rest, region))
                    ev.append(("N", rest_n))
                    ev.extend(("X", e) for e in ev_x)
                    ev.extend(("Y", e) for e in ev_y)
                    ev.extend(("S", e) for e in ev_s)
                    ev.extend(("Z", e) for e in ev_z)
                    ev.append(("W", ev_w))
                    ev.extend(("M", e, q0, new_w) for e, q0 in ev_m)
                    ev.extend(("D", e) for e in ev_d)
                if dest == g:
                    pending[g] = moved_pending
                else:
                    pending[g] = p - group
                    pending[dest] |= moved_pending
                if not members[g]:
                    del members[g]
            if rule == "class" or not moved_any or region <= cap:
                break
            d["extra_passes"] += 1
        if catch == "last":
            enlarge()
        d["post_region_max"] = max(d["post_region_max"], region)
        if ev is not None:
            ev.append(("E", k, region, pass_no))
        if stop_after is not None and k + 1 >= stop_after:   # the event test and a state dump need no more
            return {"stopped": k + 1, "stats": dict(stats), "d": dict(d)}
        mv.append((b_n, b_real, b_old, b_new, region_before - region))
        pb.append((q_m, q_blk, q_dir, region_before))
        if rule != "class":
            min_group = min(min_group, min(len(m) for m in members.values()))
        if k in probes:
            if targets is None:
                targets = [e for e in range(n_ent) if size[e] > 0]
            for e in range(n_ent):
                sig_ours[e] += (gtop[key[e]] if key[e] is not None else tops[0],)
                sig_naive[e] += (cover(size[e]),)
        live = [gtop[key[e]] for e in range(n_ent) if size[e] > 0] if (k + 1) % max(1, epochs // 10) == 0 else None
        if live:
            width_sum += sum(live) / len(live)
            width_obs += 1
    mean_width = width_sum / width_obs
    if rule != "class":
        stats["min_group"] = min_group
        stats["groups_final"] = len(members)
    if attack:
        # The queried entity exists at the first probe; its candidates are all entities with its signature, including
        # ones that had no records yet at some probe (they read their cohort's width, as any query on an empty entity does).
        for name, sig in (("ours", sig_ours), ("naive", sig_naive)):
            groups = Counter(sig.values())
            sizes = sorted(groups[sig[e]] for e in targets)
            n = len(sizes)
            stats[f"attack_{name}_entities"] = n
            stats[f"attack_{name}_min_set"] = sizes[0] if n else 0
            stats[f"attack_{name}_below_alpha"] = round(sum(1 for x in sizes if x < alpha) / n, 4) if n else 0
            stats[f"attack_{name}_unique"] = round(sum(1 for x in sizes if x == 1) / n, 4) if n else 0
            stats[f"attack_{name}_median_set"] = sizes[n // 2] if n else 0
    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))]
    h3c = {"boundaries": epochs, "inserts": epochs * step, "new_entity_first_run_blocks": new_w0,
           "moved_entities": sum(m[0] for m in mv), "moved_with_records": sum(m[1] for m in mv),
           "sum_w_old": sum(m[2] for m in mv), "sum_w_new": sum(m[3] for m in mv), "flushed": sum(m[4] for m in mv),
           "boundaries_with_moves": sum(1 for m in mv if m[0]),
           "per_boundary_old_plus_new": {q: pct([m[2] + m[3] for m in mv], q) for q in (0.5, 0.9, 0.99, 1.0)},
           "per_boundary_moved": {q: pct([m[0] for m in mv], q) for q in (0.5, 0.9, 0.99, 1.0)}}
    stats["h3c"] = h3c
    import math
    if stacks:                                         # trial 11: the carried list, the N new updates and the moved table
        ns = [(window + 1) * step + mv[i][0] for i in range(len(pb))]
        d["ring_sort_nlog2_sum"] = int(sum(n * math.log2(n) ** 2 for n in ns))
        d["ring_sort_items_max"] = max(ns)
    sortn = [r + m for m, _, _, r in pb]               # items in the boundary's gather sort (R plus moved table)
    stats["h3d"] = {"pending_moves": sum(x[0] for x in pb), "pending_blocks": sum(x[1] for x in pb),
                    "dir_only": sum(x[2] for x in pb), "catch_moves": d["catch_moves"], "catch_blocks": d["catch_blocks"],
                    "first_blocks": d["first_blocks"],
                    "sort_items_sum": sum(sortn), "sort_items_max": max(sortn),
                    "sort_nlog2_sum": sum(n * math.log2(max(n, 2)) ** 2 for n in sortn),
                    "per_boundary_blocks": {q: pct([x[1] for x in pb], q) for q in (0.5, 0.9, 1.0)},
                    "per_boundary_moves": {q: pct([x[0] for x in pb], q) for q in (0.5, 0.9, 1.0)},
                    "per_boundary_dir": {q: pct([x[2] for x in pb], q) for q in (0.5, 0.9, 1.0)}}
    if stacks or rule == "lockstep":                   # trial 11; lockstep reports its passes and R, its other counters are zero
        stats["t11"] = {x: d.get(x, 0) for x in ("ring_taken", "stack_taken", "stale_pops", "ring_sort_nlog2_sum", "ring_sort_items_max", "extra_passes", "post_region_max")}
    return {"scheme": scheme, "rule": rule, "split": split, "alpha": alpha, "cap": cap, "classes_final": len(tops) - 1,
            "mean_width": round(mean_width, 2), "peak_region": peak,
            "cost_at_peak": round(mean_width + kappa * (cap + step), 2),
            **stats}


def main():
    fmt, path, kind, scheme, alpha, cap = sys.argv[1:7]
    epochs = int(sys.argv[7]) if len(sys.argv) > 7 else 200
    attack = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    rule = sys.argv[9] if len(sys.argv) > 9 else "cohort"
    split = int(sys.argv[10]) if len(sys.argv) > 10 else 1
    catch = sys.argv[11] if len(sys.argv) > 11 else "insert"
    companions = sys.argv[12] if len(sys.argv) > 12 else "table"
    stacks = int(sys.argv[13]) if len(sys.argv) > 13 else 0
    count = sys.argv[14] if len(sys.argv) > 14 else "all"
    stream, n = load(fmt, path, kind)
    print(path, kind, simulate(stream, n, scheme, int(alpha), int(cap), epochs, attack=attack, rule=rule, split=split, catch=catch, companions=companions, stacks=stacks, count=count), flush=True)


if __name__ == "__main__":
    main()
