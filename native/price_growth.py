#!/usr/bin/env python3
"""Pricing: static padding of entity classes and the cost of growth under batched promotion.

Input: the JSON from entity_sizes.py (record counts per entity at five time snapshots, 20% of records apart).
Standard library only, so it runs beside the data.

Static, at the last snapshot: total padded records over real records for power-of-two classes and for Bost and
Fouque's optimal classes with at least alpha entities each (dynamic programming over distinct sizes).
Growth, for each period between snapshots: classes fixed at the period's start; entities whose size passes their
class width cross; overflow is the records above the width, which the design holds in the scanned region R until the
entity is promoted in a group of at least alpha.

Usage: python3 price_growth.py data.json [kind ...]     (kind: user, item; default both)
       python3 price_growth.py --selftest
"""
import json
import sys
from collections import Counter


def pow2(n):
    return 1 << (n - 1).bit_length() if n > 1 else 1


def bf_classes(sizes, alpha):
    """Upper bounds of Bost and Fouque's optimal classes: contiguous runs of sorted distinct sizes, each run holding at
    least alpha entities, minimising sum over entities of (run maximum - size). Returns the sorted run maxima."""
    hist = sorted(Counter(sizes).items())
    v = [s for s, _ in hist]
    c = [n for _, n in hist]
    V = len(v)
    pc, ps = [0] * (V + 1), [0] * (V + 1)        # prefix counts and prefix sums of sizes
    for i in range(V):
        pc[i + 1] = pc[i] + c[i]
        ps[i + 1] = ps[i] + c[i] * v[i]
    INF = float("inf")
    best, cut = [INF] * (V + 1), [0] * (V + 1)
    best[0] = 0
    for j in range(1, V + 1):                     # run covers distinct sizes i..j-1, maximum v[j-1]
        top = v[j - 1]
        i = j - 1
        while i >= 0 and pc[j] - pc[i] < alpha:
            i -= 1
        while i >= 0:
            if best[i] < INF:
                cost = best[i] + top * (pc[j] - pc[i]) - (ps[j] - ps[i])
                if cost < best[j]:
                    best[j], cut[j] = cost, i
            i -= 1
    if best[V] == INF:                            # fewer than alpha entities in total: one class
        return [v[-1]]
    tops, j = [], V
    while j > 0:
        tops.append(v[j - 1])
        j = cut[j]
    return sorted(tops)


def ladder_classes(sizes, alpha, ratio=2):
    """Geometric ladder (widths ratio^k). Walking down from the top rung, lower rungs join the current class (padding
    up to its top) until it holds at least alpha entities; a short remainder at the bottom joins the class above."""
    top = max(sizes)
    rungs, w = [1], 1
    while w < top:
        w *= ratio
        rungs.append(w)
    cnt = Counter(width(n, rungs) for n in sizes)
    classes, acc = [], 0                           # class tops, from high to low
    for r in reversed(rungs):
        if not classes or acc >= alpha:
            classes.append(r)
            acc = 0
        acc += cnt.get(r, 0)
    if acc < alpha and len(classes) > 1:
        classes.pop()                              # bottom remainder pads up to the class above
    return sorted(classes)


def hybrid_classes(sizes, alpha, cutoff):
    """Bost and Fouque's classes for sizes up to cutoff, the alpha-merged ladder above it."""
    low = [n for n in sizes if n <= cutoff]
    high = [n for n in sizes if n > cutoff]
    tops = bf_classes(low, alpha) if len(low) >= alpha else ([cutoff] if low else [])
    if high:
        tops += [w for w in ladder_classes(high, alpha) if w > cutoff]
    return sorted(set(tops))


def hybrid_sweep(snaps, alpha):
    """Padding at the last snapshot and growth over the last period, for cutoffs at size percentiles."""
    final = [n for n in snaps["t5"] if n > 0]
    s = sorted(final)
    out = []
    for q in (0.5, 0.9, 0.99, 0.999, 1.0):
        cutoff = s[min(int(q * len(s)), len(s) - 1)]
        tops = hybrid_classes(final, alpha, cutoff)
        pad = sum(width(n, tops) for n in final) / sum(final)
        a, b = snaps["t4"], snaps["t5"]
        live = [n for n in a if n > 0]
        gt = hybrid_classes(live, alpha, sorted(live)[min(int(q * len(live)), len(live) - 1)])
        pend = Counter()
        for n0, n1 in zip(a, b):
            if n0:
                w = width(n0, gt)
                if n1 > w:
                    pend[w] += 1
        stuck = sum(m for m in pend.values() if m < alpha)
        out.append({"cutoff_pct": q, "cutoff": cutoff, "classes": len(tops), "padding": round(pad, 3),
                    "crossing": sum(pend.values()), "crossing_in_unfilled_classes": stuck})
    return out


def joint_classes(n0, n1, alpha, kappa, headroom=(1, 1.25, 1.5, 2, 3, 4)):
    """Classes minimising per-query cost under uniform queries over entities: mean padded width, plus kappa times the
    time-averaged overflow region, alpha^2 g / (2 lambda) records per class, where lambda is the number
    of the class's entities that cross its top in the period and g their mean overflow. Every class holds at least
    alpha entities. A class's top may sit above its largest member by a headroom factor, but below the next class's
    smallest member, so each entity still maps to the smallest top at or above its size. Sizes are taken at the
    period start (n0); n1 is the size at its end."""
    import bisect
    pairs = [(a, b) for a, b in zip(n0, n1) if a > 0]
    E = len(pairs)
    hist = sorted(Counter(a for a, _ in pairs).items())
    v = [s for s, _ in hist]
    c = [m for _, m in hist]
    V = len(v)
    idx = {s: k for k, s in enumerate(v)}
    pc = [0] * (V + 1)
    for k in range(V):
        pc[k + 1] = pc[k] + c[k]
    # candidate tops for a run ending at member index j-1: v[j-1] times each headroom, below v[j] unless last
    cand = []
    for j in range(1, V + 1):
        lim = v[j] if j < V else float("inf")
        cand.append(sorted({max(v[j - 1], int(v[j - 1] * h)) for h in headroom if int(v[j - 1] * h) < lim} | {v[j - 1]}))
    flat = sorted({(tau, j) for j in range(1, V + 1) for tau in cand[j - 1]})
    taus = [x for x, _ in flat]
    cross = {key: [] for key in flat}               # (tau, j) -> [(start index, overflow)]
    for a, b in pairs:
        if b > a:
            lo = idx[a]
            for k in range(bisect.bisect_left(taus, a), bisect.bisect_left(taus, b)):
                tau, j = flat[k]
                if lo <= j - 1:                     # entity can be a member of a run ending at j-1
                    cross[(tau, j)].append((lo, b - tau))
    INF = float("inf")
    best, cut, top_of = [INF] * (V + 1), [0] * (V + 1), [0] * (V + 1)
    best[0] = 0.0
    for j in range(1, V + 1):
        for tau in cand[j - 1]:
            lam = [0] * (j + 1)
            ovf = [0] * (j + 1)
            for lo, o in cross[(tau, j)]:
                lam[lo] += 1
                ovf[lo] += o
            for k in range(j - 1, -1, -1):
                lam[k] += lam[k + 1]
                ovf[k] += ovf[k + 1]
            for i in range(j - 1, -1, -1):
                n = pc[j] - pc[i]
                if n < alpha or best[i] == INF:
                    continue
                region = alpha * alpha * (ovf[i] / lam[i]) / (2 * lam[i]) if lam[i] else 0.0
                cost = best[i] + tau * n / E + kappa * region
                if cost < best[j]:
                    best[j], cut[j], top_of[j] = cost, i, tau
    if best[V] == INF:
        return [v[-1]], INF
    tops, j = [], V
    while j > 0:
        tops.append(top_of[j])
        j = cut[j]
    return sorted(tops), best[V]


def objective(n0, n1, tops, alpha, kappa):
    """The same per-query cost for any class set (entities above the top class are ignored)."""
    pairs = [(a, b) for a, b in zip(n0, n1) if a > 0]
    E = len(pairs)
    reads, lam, ovf = 0, Counter(), Counter()
    for a, b in pairs:
        w = width(a, tops)
        reads += w
        if b > w:
            lam[w] += 1
            ovf[w] += b - w
    region = sum(alpha * alpha * (ovf[w] / lam[w]) / (2 * lam[w]) for w in lam)
    return reads / E, region, reads / E + kappa * region


def width(n, tops):
    lo, hi = 0, len(tops) - 1
    if n > tops[-1]:
        return None
    while lo < hi:
        m = (lo + hi) // 2
        lo, hi = (m + 1, hi) if tops[m] < n else (lo, m)
    return tops[lo]


def static(sizes, alpha):
    real = sum(sizes)
    tops = bf_classes(sizes, alpha)
    return {"pow2": sum(pow2(n) for n in sizes) / real,
            f"bf{alpha}": sum(width(n, tops) for n in sizes) / real,
            f"bf{alpha}_classes": len(tops)}


def growth(snaps, alpha, scheme="bf"):
    rows, total = [], sum(snaps["t5"])
    for k in range(1, 5):
        a, b = snaps[f"t{k}"], snaps[f"t{k + 1}"]
        live = [n for n in a if n > 0]
        tops = bf_classes(live, alpha) if scheme == "bf" else ladder_classes(live, alpha)
        crossing, overflow, pending = 0, 0, Counter()
        for n0, n1 in zip(a, b):
            if n0 == 0:
                continue                           # a new entity enters at the class of its first records
            w = width(n0, tops)
            if n1 > w:
                crossing += 1
                overflow += n1 - w
                pending[w] += 1
        small = sum(1 for w, m in pending.items() if m < alpha)
        rows.append({"scheme": scheme, "period": f"t{k}->t{k + 1}", "entities": len(live), "classes": len(tops), "crossing": crossing,
                     "overflow_records": overflow, "overflow_share_of_all_records": overflow / total,
                     "classes_with_pending_below_alpha": small, "classes_with_pending": len(pending)})
    return rows


def selftest():
    sizes = [1] * 50 + [2] * 50 + [3] * 50 + [10] * 50
    if bf_classes(sizes, 50) != [1, 2, 3, 10] or bf_classes(sizes, 100) != [2, 10]:
        print("SELFTEST FAIL: clustering", bf_classes(sizes, 50), bf_classes(sizes, 100))
        return 1
    # brute force on a small random case
    import itertools, random
    r = random.Random(3)
    s = [r.choice([1, 1, 1, 2, 2, 3, 5, 8, 13]) for _ in range(60)]
    vals = sorted(set(s))
    cnt = Counter(s)
    best = None
    for m in range(len(vals)):
        for cuts in itertools.combinations(range(1, len(vals)), m):
            b = [0, *cuts, len(vals)]
            runs = [vals[b[i]:b[i + 1]] for i in range(len(b) - 1)]
            if all(sum(cnt[x] for x in run) >= 10 for run in runs):
                cost = sum(sum(cnt[x] * (run[-1] - x) for x in run) for run in runs)
                best = cost if best is None else min(best, cost)
    tops = bf_classes(s, 10)
    got = sum(width(n, tops) - n for n in s)
    if got != best:
        print("SELFTEST FAIL: DP cost", got, "brute force", best)
        return 1
    # joint optimiser: its cost equals the objective of its own classes, and with kappa = 0 it pads no more than BF
    r2 = random.Random(5)
    a0 = [r2.choice([1, 2, 3, 4, 6, 9, 14]) for _ in range(400)]
    a1 = [x + r2.choice([0, 0, 1, 2, 5]) for x in a0]
    for kappa in (0.0, 0.01):
        tops, cost = joint_classes(a0, a1, 20, kappa)
        o = objective(a0, a1, tops, 20, kappa)[2]
        if abs(o - cost) > 1e-9:
            print("SELFTEST FAIL: joint cost", cost, "objective", o)
            return 1
    tj, _ = joint_classes(a0, a1, 20, 0.0)
    tb = bf_classes(a0, 20)
    if objective(a0, a1, tj, 20, 0)[0] > objective(a0, a1, tb, 20, 0)[0] + 1e-9:
        print("SELFTEST FAIL: joint at kappa 0 pads more than BF")
        return 1
    print("SELFTEST PASS: clustering matches hand cases and brute force; joint optimiser consistent")
    return 0


def main(path, kinds):
    d = json.load(open(path))
    for kind in kinds:
        snaps = d[kind]
        final = [n for n in snaps["t5"] if n > 0]
        print(f"\n{path} {kind}: {len(final):,} entities, {sum(final):,} records")
        for alpha in (100, 1000):
            print(" static", {k: round(x, 3) if isinstance(x, float) else x for k, x in static(final, alpha).items()})
        for alpha in (100, 1000):
            lt = ladder_classes(final, alpha)
            print(f" static ladder{alpha}", round(sum(width(n, lt) for n in final) / sum(final), 3), len(lt), "classes")
        for scheme in ("bf", "ladder"):
          for alpha in (100, 1000):
            for row in growth(snaps, alpha, scheme):
                print(f" alpha {alpha}", {k: round(x, 4) if isinstance(x, float) else x for k, x in row.items()})
    return 0


def main_sweep(path, kinds):
    d = json.load(open(path))
    for kind in kinds:
        for alpha in (100, 1000):
            for row in hybrid_sweep(d[kind], alpha):
                print(path, kind, "alpha", alpha, row, flush=True)
    return 0


def main_joint(path, kinds, kappas=(1 / 390, 1 / 100)):
    d = json.load(open(path))
    for kind in kinds:
        n0, n1 = d[kind]["t4"], d[kind]["t5"]
        live = [n for n in n0 if n > 0]
        for alpha in (100, 1000):
            for kappa in kappas:
                cands = {"bf": bf_classes(live, alpha), "ladder": ladder_classes(live, alpha)}
                s = sorted(live)
                cands["hybrid99"] = hybrid_classes(live, alpha, s[int(0.99 * len(s))])
                cands["joint"] = joint_classes(n0, n1, alpha, kappa)[0]
                for name, tops in cands.items():
                    r, reg, tot = objective(n0, n1, tops, alpha, kappa)
                    print(f"{path} {kind} alpha {alpha} kappa {kappa:.4f} {name:8} classes {len(tops):4} "
                          f"mean width {r:9.2f} region {reg:12.0f} cost {tot:9.2f}", flush=True)
    return 0


def main_holdout(path, kinds, kappa=1 / 390):
    """Classes fitted on period t3 -> t4, scored on t4 -> t5 (sizes at t4)."""
    d = json.load(open(path))
    for kind in kinds:
        s = d[kind]
        fit0, fit1, n0, n1 = s["t3"], s["t4"], s["t4"], s["t5"]
        live_fit = [n for n in fit0 if n > 0]
        for alpha in (100, 1000):
            cands = {"ladder": ladder_classes(live_fit, alpha),
                     "joint": joint_classes(fit0, fit1, alpha, kappa)[0],
                     "joint_insample": joint_classes(n0, n1, alpha, kappa)[0]}
            for name, tops in cands.items():
                if max(n0) > tops[-1]:
                    tops = tops[:-1] + [max(n0)]       # an entity above the top class pads to the largest size
                r, reg, tot = objective(n0, n1, tops, alpha, kappa)
                print(f"{path} {kind} alpha {alpha} {name:14} classes {len(tops):4} mean width {r:9.2f} "
                      f"region {reg:12.0f} cost {tot:9.2f}", flush=True)
    return 0


if __name__ == "__main__":
    if "--holdout" in sys.argv:
        args = [x for x in sys.argv[1:] if x != "--holdout"]
        sys.exit(main_holdout(args[0], args[1:] or ["user", "item"]))
    if "--joint" in sys.argv:
        args = [x for x in sys.argv[1:] if x != "--joint"]
        sys.exit(main_joint(args[0], args[1:] or ["user", "item"]))
    if "--sweep" in sys.argv:
        args = [x for x in sys.argv[1:] if x != "--sweep"]
        sys.exit(main_sweep(args[0], args[1:] or ["user", "item"]))
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main(sys.argv[1], sys.argv[2:] or ["user", "item"]))
