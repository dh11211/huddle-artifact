#!/usr/bin/env python3
"""Summaries of load-driver runs. OUT is the path prefix a run wrote (OUT.ops.csv, OUT.bnd.csv, OUT.load.txt, OUT.err, OUT.rc)
or, for a padded-read run, OUT.pad.csv.
Usage: summarize_load.py [--warm N] OUT ...    per run: query p50 and p99 latency after N warm-up queries (default 500), write
                                               p99, maintenance boundaries with their mean duration, maintenance per update
       summarize_load.py --check OUT ...       exit 0 only if every run exited 0, completed its schedule, and its lane,
                                               payload and read-back checks found nothing
Quantiles are nearest-rank. Maintenance per update is (write service time + boundary time) / updates applied."""
import csv
import math
import os
import re
import sys


def quantile(xs, p):
    xs = sorted(xs)
    return xs[max(0, math.ceil(p * len(xs)) - 1)] if xs else float("nan")


def check(out):
    why = []
    rc = open(out + ".rc").read().strip()
    err = open(out + ".err", errors="replace").read()
    if rc != "0":
        why.append("exit " + rc)
    if not re.search(r"^VERIFY entities=\d+ bad=0 ", err, re.M):
        why.append("read-back missing or wrong")
    if os.path.exists(out + ".load.txt"):
        m = dict(kv.split("=", 1) for kv in open(out + ".load.txt").read().split())
        if m["nq_done"] != m["nq"] or m["nw_done"] != m["nw"] or m["capped"] != "0":
            why.append("schedule not completed")
        if m["lane_bad"] != "0" or m["pay_bad"] != "0":
            why.append("lane or payload check failed")
    elif not os.path.exists(out + ".pad.csv"):
        why.append("no output")
    return why


def summary(out, warm):
    if os.path.exists(out + ".pad.csv"):
        t = [float(r["ms_total"]) for r in csv.DictReader(open(out + ".pad.csv"))]
        return f"{out}: {len(t)} reads, median {quantile(t, .5):.2f} ms"
    ops = list(csv.DictReader(open(out + ".ops.csv")))
    q = [float(o["lat_ms"]) for o in ops if o["kind"] == "0" and int(o["idx"]) >= warm]
    w = [float(o["lat_ms"]) for o in ops if o["kind"] != "0"]
    svc = [float(o["svc_ms"]) for o in ops if o["kind"] != "0"]
    dur = [float(b["end_ms"]) - float(b["start_ms"]) for b in csv.DictReader(open(out + ".bnd.csv"))]
    maint = (sum(svc) + sum(dur)) / len(svc) if svc else float("nan")
    mean = sum(dur) / len(dur) / 1e3 if dur else float("nan")
    return (f"{out}: {len(q)} queries, p50 {quantile(q, .5):.2f} ms, p99 {quantile(q, .99):.2f} ms; {len(w)} writes, "
            f"p99 {quantile(w, .99):.2f} ms; {len(dur)} boundaries, mean {mean:.2f} s; maintenance per update {maint:.2f} ms")


def main(argv):
    if argv[:1] == ["--check"]:
        bad = 0
        for out in argv[1:]:
            why = check(out) if os.path.exists(out + ".rc") else ["not run"]
            bad += bool(why)
            print(f"{os.path.basename(out)}: {'; '.join(why) or 'ok'}")
        print("CHECK PASS load" if not bad and argv[1:] else "CHECK FAIL load")
        return 1 if bad or not argv[1:] else 0
    warm = 500
    if argv[:1] == ["--warm"]:
        warm, argv = int(argv[1]), argv[2:]
    for out in argv:
        print(summary(out, warm))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
