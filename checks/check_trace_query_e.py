#!/usr/bin/env python3
"""Whole-read trace check of the built path: the ordered host trace of a query is the same across entity cases at one width.
Input: a trace from a run with QALL=1 (tag 6 = one query, a = entity), OUT.cases (entity, start, p, W, form) and the classes file of
fixtures/query. Entries as in check_trace_h3b.py: tree << 40 | rw << 32 | index. ORAM trees compare by (tree, rw, depth), public trees
by (tree, rw, index).
 1. Coverage. Each case occurs: full run p = W, part-physical run p < W, empty, all tombstoned, records in R, none in R. At the
    widest-covered W at least two cases meet, and the run prints which cases meet at which W.
 2. Same trace. Per W, every query's ordered sequence is identical, whatever its case.
 3. Schedule. Each query's trace holds the directory, W reads, R's chunks (marker 0xE003), the 28 steps of the 128-wide shortlist
    network (marker 0xE006), then for each of the k answers one slot-to-id pass of F slots (marker 0xE004) and one payload read, then
    the merge's 55 network steps (marker 0xE005) and no access after the merge. Counts are predicted from W, F and k, not from
    another query.
 4. Paths and leaves. Every ORAM access is six root-to-leaf paths with the write-back repeating the first, eviction leaves follow the
    public schedule, and access leaves pass Kolmogorov-Smirnov against uniform at a Bonferroni-corrected 0.001.
 5. Form. The enclave's form is W >= THR for every query. A two-tier query's schedule is ceil(W / 36) code-block accesses and RR
    fetches on the data tree, and 2 + RR map accesses, each plus the directory's one; a full read's is min(W, 216) data and 2 map
    accesses plus the directory's. Two-tier queries are also labelled 'codes' (the run has more than RR blocks) or 'nocodes'; with
    --need-forms both must meet at one two-tier width.
Usage: check_trace_query_e.py TRACE.bin CASES CLASSES F K RR THR [--need-forms]"""
import collections, json, math, os, sys
import numpy as np
sys.path.insert(0, os.environ.get('H3_DIR', os.path.dirname(os.path.abspath(__file__))))
from check_trace_h3b import read, split, depth, bitrev, ks_crit

PAY_MARK, MERGE_MARK, CHUNK = 0xE004, 0xE005, 0xE003
MERGE_STEPS = 55
SHORT_MARK, SHORT_STEPS = 0xE006, 28   # the 128-wide shortlist network, 1 + 2 + ... + 7 steps
READ_CAP = 216  # one_read clamps W to 216 per shard, and this check runs one shard


def public(t):
    return (t >> 12) == 0xE


def seq_key(e):
    t, rw, n = split(e)
    d = depth(n)
    return tuple((int(a), int(b), int(c) if public(int(a)) else int(x)) for a, b, c, x in zip(t, rw, n, d))


def runs(t):
    """Tree ids in order with adjacent repeats collapsed."""
    if len(t) == 0:
        return []
    return [int(t[0])] + [int(b) for a, b in zip(t[:-1], t[1:]) if a != b]


def label(p, W, c):
    s = set()
    if c['size'] == 0:
        s.add('empty')
    if c['tomb']:
        s.add('tombstoned')
    if c['size'] > 0 and not c['tomb']:
        s.add('full' if p == W else 'part')
    if c['size'] > 0:
        s.add('inR' if c['size'] > p else 'noR')
    return s


def tree_depth(rows):
    return max(int(depth(n).max()) for n in rows)


def schedule(e, W, F, K, data, pay, fails, ent, tt=0, rr=0, mapt=None):
    t = split(e)[0]
    acc = lambda tree: int((t == tree).sum())
    D = tree_depth([split(e)[2][t == data]]); Dp = tree_depth([split(e)[2][t == pay]])
    nd = (-(-W // 36) + rr + 1) if tt else (min(W, READ_CAP) + 1)
    if acc(data) != nd * 6 * (D + 1):
        fails.append(('schedule', ent, 'data tree', acc(data), 'predicted', nd * 6 * (D + 1)))
    if mapt is not None:
        Dm = tree_depth([split(e)[2][t == mapt]])
        nm = (2 + rr + 1) if tt else 3
        if acc(mapt) != nm * 6 * (Dm + 1):
            fails.append(('schedule', ent, 'map tree', acc(mapt) / (6 * (Dm + 1)), 'predicted', nm))
    if acc(pay) % (6 * (Dp + 1)) or acc(pay) // (6 * (Dp + 1)) != K:
        fails.append(('schedule', ent, 'payload accesses', acc(pay) / (6 * (Dp + 1)), 'predicted', K))
    if acc(MERGE_MARK) != MERGE_STEPS:
        fails.append(('schedule', ent, 'merge steps', acc(MERGE_MARK)))
    per = ((F // 8) * 8 + 63) // 64
    if acc(PAY_MARK) != K * per:
        fails.append(('schedule', ent, 'slot passes', acc(PAY_MARK), 'predicted', K * per))
    if acc(CHUNK) == 0:
        fails.append(('schedule', ent, 'no R scan'))
    if acc(SHORT_MARK) != SHORT_STEPS:
        fails.append(('schedule', ent, 'shortlist steps', acc(SHORT_MARK), 'predicted', SHORT_STEPS))
    # R's chunks, the shortlist network, the slot passes, the payload reads, the merge, in that order; nothing after the merge
    ic, ish, im, ip = (np.flatnonzero(t == x) for x in (CHUNK, SHORT_MARK, MERGE_MARK, PAY_MARK))
    if len(ic) and len(ish) and len(im) and len(ip) and not (ic[-1] < ish[0] and ish[-1] < ip[0] and ip[-1] < im[0]):
        fails.append(('schedule', ent, 'phases out of order'))
    if len(im) and (im[-1] + 1 != len(t) or im[-1] - im[0] + 1 != len(im)):
        fails.append(('schedule', ent, 'an access inside or after the merge'))
    mid = t[ish[-1] + 1:im[0]] if len(ish) and len(im) else t
    tail = [x for x in runs(mid) if x in (PAY_MARK, pay)]
    if tail != [PAY_MARK, pay] or any(x not in (PAY_MARK, pay) for x in runs(mid)):
        fails.append(('schedule', ent, 'not K passes then K payload reads between the shortlist and the merge', runs(mid)[:6]))


def paths_and_leaves(qs, fails):
    per = collections.defaultdict(list)
    for _, _, _, e in qs:
        t, _, n = split(e)
        for tt in set(t.tolist()):
            if not public(tt):
                per[tt].append(n[t == tt])
    alpha = 0.001 / max(1, len(per))
    worst = 0.0
    for tt, rows in sorted(per.items()):
        D = tree_depth(rows); P = D + 1
        acc, ev, bad = [], [], 0
        for n in rows:
            if len(n) % (6 * P):
                fails.append(('paths', hex(tt), 'partial access')); continue
            g = n.reshape(-1, 6, P)
            lv = g[:, :, D] - ((1 << D) - 1)
            for d in range(P):
                bad += int((g[:, :, d] != ((1 << D) + lv >> (D - d)) - 1).sum())
            bad += int((g[:, 1, :] != g[:, 0, :]).sum())
            acc.extend(lv[:, 0].tolist())
            for row in lv:
                ev.extend([int(row[2]), int(row[4])])
        if bad:
            fails.append(('paths', hex(tt), 'not root-to-leaf', bad))
        c0 = bitrev(ev[0], D)
        off = sum(ev[k] != bitrev((c0 + k) % (1 << D), D) for k in range(len(ev)))
        if off:
            fails.append(('eviction', hex(tt), 'off schedule', off))
        u = np.sort((np.asarray(acc, float) + 0.5) / (1 << D))
        r = float(np.max(np.abs(u - (np.arange(1, len(u) + 1) - 0.5) / len(u)))) / ks_crit(alpha, len(u))
        worst = max(worst, r)
        print(f'  tree 0x{tt:04x}: depth {D}, {len(acc)} accesses, leaves against uniform {r:.2f} of the critical value')
        if r > 1:
            fails.append(('leaves', hex(tt), r))
    return worst


def check(qs, cases, cl, F, K, need_all=True, rr=0, thr=1 << 30, need_forms=False):
    fails = []
    by_w = collections.defaultdict(list)
    form = {}
    for i, tag, e_id, e in qs:
        if tag != 6:
            continue
        _, p, W, tt = (cases[e_id] + (0,))[:4]
        if tt != int(W >= thr):
            fails.append(('form', e_id, W, tt, 'not W >= THR'))
        form[W] = tt
        by_w[W].append((e_id, p, e))
    forms = collections.defaultdict(collections.Counter)
    seen = collections.Counter()
    meet = {}
    all_trees = collections.Counter()
    for _, _, _, e in qs:
        all_trees.update(split(e)[0].tolist())
    oram = [t for t in all_trees if not public(t)]
    for W, rows in sorted(by_w.items()):
        labs = collections.Counter()
        shapes = collections.defaultdict(list)
        for e_id, p, e in rows:
            for x in label(p, W, cl[str(e_id)]):
                labs[x] += 1; seen[x] += 1
            if form.get(W) and cl[str(e_id)]['size'] > 0 and p > 0:
                x = 'codes' if p > rr else 'nocodes'
                labs[x] += 1; forms[W][x] += 1
            shapes[seq_key(e)].append(e_id)
        meet[W] = dict(labs)
        print(f'W = {W}: {len(rows)} queries, {len(shapes)} distinct ordered traces, entries {sorted({len(e) for _, _, e in rows})}, cases {dict(labs)}')
        if len(shapes) != 1:
            fails.append(('same trace', W, len(shapes), sorted(len(v) for v in shapes.values())))
    if not by_w:
        fails.append(('coverage', 'no queries'))
        return fails
    # the payload tree is the one read after the last slot pass and before the merge
    _, _, e0 = next(iter(by_w.values()))[0]
    t0 = split(e0)[0]
    im, ip = np.flatnonzero(t0 == MERGE_MARK), np.flatnonzero(t0 == PAY_MARK)
    seg = (t0[ip[-1] + 1:im[0]] if ip[-1] < im[0] else t0[ip[-1] + 1:]) if len(im) and len(ip) else t0[:0]
    pay = ([x for x in runs(seg) if x in oram] or [None])[-1]
    counts = {t: int((t0 == t).sum()) for t in oram}
    # the first tree touched is the small map behind the directory; the data tree is the deepest ORAM tree other than the payload tree
    data = max((x for x in oram if x != pay), key=lambda x: int(depth(split(e0)[2][t0 == x]).max()))
    print('trees', {hex(k): v for k, v in counts.items()}, 'data', hex(data), 'payload', hex(pay) if pay else None)
    mapt = next((x for x in oram if x not in (data, pay)), None)
    for W, rows in by_w.items():
        for e_id, p, e in rows:
            schedule(e, W, F, K, data, pay, fails, e_id, form.get(W, 0), rr, mapt)
    print('two-tier widths and run cases', {W: dict(c) for W, c in sorted(forms.items())})
    if need_forms and not any(c['codes'] and c['nocodes'] for c in forms.values()):
        fails.append(('coverage', 'no two-tier width where runs with and without codes meet'))
    want = {'full', 'part', 'empty', 'tombstoned', 'inR', 'noR'}
    if need_all and want - set(seen):
        fails.append(('coverage', 'cases missing', sorted(want - set(seen))))
    print('cases overall', dict(seen))
    paths_and_leaves([q for q in qs if q[1] == 6], fails)
    return fails


if __name__ == '__main__':
    tr, cf, clf, F, K, RR, THR = sys.argv[1:8]
    cases = {}
    for line in open(cf):
        e, s, p, w, tt = map(int, line.split(','))
        cases[e] = (s, p, w, tt)
    fails = check(read(tr), cases, json.load(open(clf))['ent'], int(F), int(K), rr=int(RR), thr=int(THR), need_forms='--need-forms' in sys.argv)
    print('RESULT', 'PASS' if not fails else f'FAIL {len(fails)}')
    for f in fails[:12]:
        print(' ', f)
    sys.exit(1 if fails else 0)
