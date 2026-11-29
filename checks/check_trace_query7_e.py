#!/usr/bin/env python3
"""Whole-read trace check on seven workers. Worker threads interleave in the trace, so the ordered comparison of
check_trace_query_e.py does not apply to the parallel phases. This check compares, per width: each ORAM tree's own (rw, depth)
sequence; each marker's multiset of public indices; and the serial part from the shortlist network's first step to the end, in order
(28 shortlist steps, K slot passes, K payload reads, then the merge's 55 steps and nothing after them). Then the schedule (data
accesses per shard tree are predicted from W) and the path and leaf check, per tree. The form must be W >= THR, and a two-tier
width's per-shard data accesses are ceil(ceil(W / 7) / 36) + RR and its map accesses 2 + RR, shard 0 adding the directory's one to
each, as for the full read. Input as check_trace_query_e.py.
Usage: check_trace_query7_e.py TRACE.bin CASES CLASSES F K RR THR [--need-forms]"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get('H3_DIR', os.path.dirname(os.path.abspath(__file__))))
from check_trace_h3b import read, split, depth
from check_trace_query_e import PAY_MARK, MERGE_MARK, CHUNK, MERGE_STEPS, SHORT_MARK, SHORT_STEPS, public, runs, label, paths_and_leaves

SHARDS = 7


def shape(e):
    """Per tree, in sorted tree order; the serial tail exactly as it occurred."""
    t, rw, n = split(e)
    d = depth(n)
    out = []
    for tt in sorted(set(t.tolist())):
        m = t == tt
        if public(tt):
            out.append((tt, tuple(sorted(zip(rw[m].tolist(), n[m].tolist())))))
        else:
            out.append((tt, tuple(rw[m].tolist()), tuple(d[m].tolist())))
    ish = np.flatnonzero(t == SHORT_MARK)
    last = ish[0] if len(ish) else 0                       # the serial part starts at the shortlist network
    tail = tuple((int(a), int(b), int(c) if public(int(a)) else int(x)) for a, b, c, x in zip(t[last:], rw[last:], n[last:], d[last:]))
    return tuple(out), tail


def schedule(e, K, F, fails, ent):
    t, _, n = split(e)
    im, ic, ip, ish = (np.flatnonzero(t == x) for x in (MERGE_MARK, CHUNK, PAY_MARK, SHORT_MARK))
    if len(im) != MERGE_STEPS:
        fails.append(('schedule', ent, 'merge steps', len(im)))
    if len(ish) != SHORT_STEPS:
        fails.append(('schedule', ent, 'shortlist steps', len(ish)))
    if not len(ic):
        fails.append(('schedule', ent, 'no R scan'))
    if len(ic) and len(ish) and len(im) and len(ip) and not (ic[-1] < ish[0] and ish[-1] < ip[0] and ip[-1] < im[0]):
        fails.append(('schedule', ent, 'phases out of order'))
    if len(im) and (im[-1] + 1 != len(t) or im[-1] - im[0] + 1 != len(im)):
        fails.append(('schedule', ent, 'an access inside or after the merge'))
    if len(ip) != K * (((F // 8) * 8 + 63) // 64):
        fails.append(('schedule', ent, 'slot passes', len(ip)))
    mid = t[ish[-1] + 1:im[0]] if len(ish) and len(im) and ish[-1] < im[0] else t[:0]
    rr = runs(mid)
    pays = [x for x in rr if x != PAY_MARK and not public(x)]
    if len(set(pays)) != 1 or len(rr) != 2 or rr[0] != PAY_MARK:
        fails.append(('schedule', ent, 'not K passes then K payload reads between the shortlist and the merge', rr[:6]))
        return None
    return pays[0]


def check(qs, cases, cl, F, K, rr=0, thr=1 << 30, need_forms=False):
    fails = []
    by_w = collections.defaultdict(list)
    form, forms = {}, collections.defaultdict(collections.Counter)
    for _, tag, e_id, e in qs:
        if tag == 6:
            _, p, W, tt = cases[e_id]
            if tt != int(W >= thr):
                fails.append(('form', e_id, W, tt, 'not W >= THR'))
            form[W] = tt
            if tt and cl[str(e_id)]['size'] > 0 and p > 0:
                forms[W]['codes' if -(-p // SHARDS) > rr else 'nocodes'] += 1
            by_w[W].append((e_id, p, e))
    if not by_w:
        return [('coverage', 'no queries')]
    seen = collections.Counter()
    per_w = {}
    for W, rows in sorted(by_w.items()):
        shapes = collections.defaultdict(list)
        labs = collections.Counter()
        for e_id, p, e in rows:
            for x in label(p, W, cl[str(e_id)]):
                labs[x] += 1; seen[x] += 1
            shapes[shape(e)].append(e_id)
            pay = schedule(e, K, F, fails, e_id)
        print(f'W = {W}: {len(rows)} queries, {len(shapes)} distinct shapes, cases {dict(labs)}')
        if len(shapes) != 1:
            fails.append(('same shape', W, len(shapes), sorted(len(v) for v in shapes.values())))
        t, _, n = split(rows[0][2])
        c = {}
        for tt in set(t.tolist()):
            if not public(tt) and tt != pay:
                D = int(depth(n[t == tt]).max())
                c[tt] = (D, int((t == tt).sum()) // (6 * (D + 1)))
        per_w[W] = c
    deepest = max(v[0] for c in per_w.values() for v in c.values())
    for W, c in sorted(per_w.items()):
        data = {t: a for t, (D, a) in c.items() if D == deepest}
        maps = {t: a for t, (D, a) in c.items() if D != deepest}
        print(f'  W = {W}: {len(data)} data trees, accesses {sorted(set(data.values()))}, map trees {sorted((hex(t), a) for t, a in maps.items())}')
        # one_read clamps W to 216 per shard; each shard reads the same share; shard 0 alone adds the directory's data access and map access
        share = -(-min(W, 216 * SHARDS) // SHARDS)
        if form.get(W):
            share = -(-(-(-W // SHARDS)) // 36) + rr
        want_d = {0xC000 | (q << 4): share + (q == 0) for q in range(SHARDS)}
        want_m = {0xC001 | (q << 4): 2 + (rr if form.get(W) else 0) + (q == 0) for q in range(SHARDS)}
        if data != want_d:
            fails.append(('schedule', W, 'data accesses', data, 'predicted', want_d))
        if maps != want_m:
            fails.append(('schedule', W, 'map accesses', maps, 'predicted', want_m))
    print('two-tier widths and run cases', {W: dict(c) for W, c in sorted(forms.items())})
    if need_forms and not any(c['codes'] and c['nocodes'] for c in forms.values()):
        fails.append(('coverage', 'no two-tier width where runs with and without codes meet'))
    want = {'full', 'part', 'empty', 'tombstoned', 'inR', 'noR'}
    if want - set(seen):
        fails.append(('coverage', 'cases missing', sorted(want - set(seen))))
    print('cases overall', dict(seen))
    paths_and_leaves([q for q in qs if q[1] == 6], fails)
    return fails


def main():
    path, cpath, cl, F, K = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))['ent'], int(sys.argv[4]), int(sys.argv[5])
    rr, thr, nf = int(sys.argv[6]), int(sys.argv[7]), '--need-forms' in sys.argv
    cases = {}
    for line in open(cpath):
        e, s, p, W, tt = (int(x) for x in line.split(','))
        cases[e] = (s, p, W, tt)
    qs = read(path)
    fails = check(qs, cases, cl, F, K, rr, thr, nf)
    for f in fails[:12]:
        print(' ', f)
    print('RESULT', 'PASS' if not fails else f'FAIL ({len(fails)})')
    sys.exit(1 if fails else 0)


main()
