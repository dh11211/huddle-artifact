#!/usr/bin/env python3
"""Every case of a runs.log (scripts/run_stages.sh) against its expected outcome. Each case must appear exactly once.
A case must show the pass and its checks, and, where the reference check runs, bad=0 in every reference line with some
queries on entities that have records in R.
Usage: check_e.py RUNS_LOG STAGE [STAGE ...]   (stages: correct, qtrace, setup)"""
import re, sys
from pathlib import Path

OK = [r"Z_GATE query before the pass refused", r"\bZ_DONE\b", r"Z_AFTER refused=3 of 3"]
CLEAN = OK + [r"SNAPSHOT checks=\d+ bad=0\b", r"VERIFY entities=\d+ bad=0\b", r"TT_REF mid-epoch, entities updated in this epoch queries=\d+ candidates=\d+ bad=0 r_queries=[1-9]"]
QCASES = ("1_50_94", "1_8_16", "7_8_131", "7_2_16")
SPEC = {
    "correct": {f"RUN e_{r}_{S}": (0, CLEAN) for r in ("deletes", "l_deletes") for S in (1, 7)} |
               {f"RUN ed_deploy_{S}": (0, OK + [r"DEPLOY_CHECK refused=20 of 20", r"DEPLOY_DONE updates=\d+ snapshot_bad=0\b"]) for S in (1, 7)},
    "qtrace": {f"RUN q_eq_{r}_{c}": (0, OK) for r in ("cohort", "lockstep") for c in QCASES} |
              {f"QCHECK q_eq_{r}_{c}": (0, [r"RESULT PASS"]) for r in ("cohort", "lockstep") for c in QCASES},
    "setup": {f"RUN e_setup_{S}": (0, [r"\bZ_DONE\b"]) for S in (1, 7)},
}


def main(log, stages):
    if not Path(log).exists():
        print("  FAIL no log", log); print("CHECK FAIL", " ".join(stages)); return 1
    lines = Path(log).read_text().splitlines(); bad = []
    for st in stages:
        if st not in SPEC:
            print("  FAIL unknown stage", st); print("CHECK FAIL", " ".join(stages)); return 2
        for key, (rc, pats) in SPEC[st].items():
            hit = [l for l in lines if l.startswith(key + " ")]
            if len(hit) != 1:
                bad.append((key, "appears", len(hit))); continue
            l = hit[0]; m = re.search(r"\brc=(\d+)", l); got = int(m[1]) if m else None
            if got != rc:
                bad.append((key, "rc", got, "expected", rc))
            for p in pats:
                if not re.search(p, l):
                    bad.append((key, "missing", p))
            if key.startswith("RUN ") and re.search(r"\[FATAL\]|FATAL [a-z_]", l):
                bad.append((key, "fatal in a run that must finish"))
            if key.startswith("RUN ") and st == "correct" and re.search(r"TT_REF [^T]*bad=[1-9]", l):
                bad.append((key, "a reference check found a wrong answer"))
    for b in bad:
        print("  FAIL", b)
    print("CHECK", "PASS" if not bad else "FAIL", " ".join(stages))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
