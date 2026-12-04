#!/usr/bin/env python3
"""Admit two and four workers beside one and seven (the times at two and four workers in Sections V-C and V-D).
Usage: scripts/workers_2_4.py TREE      TREE is a copy of enclave/ (scripts/build.sh load24 makes enclave_load24/).
Shard indices divide by 2 and 4 as shifts and masks (the worker count is public). Per worker count, the two-tier read takes
ceil(56/S) candidates per shard (28 and 14, as 8 at seven workers) with thresholds 100 and 113. Each replacement must match once."""
import sys, pathlib
B = pathlib.Path(sys.argv[1])
R = [
 ('Enclave/bench_h3b.cpp', 'static inline uint32_t div_s(uint32_t x, uint32_t S) { return S == 7u ? x / 7u : x; }',
  'static inline uint32_t div_s(uint32_t x, uint32_t S) { return S == 7u ? x / 7u : S == 4u ? x >> 2 : S == 2u ? x >> 1 : x; }'),
 ('Enclave/bench_h3b.cpp', 'static inline uint32_t mod_s(uint32_t x, uint32_t S) { return S == 7u ? x % 7u : 0u; }',
  'static inline uint32_t mod_s(uint32_t x, uint32_t S) { return S == 7u ? x % 7u : S == 4u ? (x & 3u) : S == 2u ? (x & 1u) : 0u; }'),
 ('Enclave/bench_h3b.cpp', '(S != 1u && S != 7u)', '(S != 1u && S != 2u && S != 4u && S != 7u)'),
 ('Enclave/setup_a.inc', '(p.S == 1u || p.S == 7u)', '(p.S == 1u || p.S == 2u || p.S == 4u || p.S == 7u)'),
 ('App/h3f_app.inc', '(S == 1 ? 50u : 8u)', '(S == 1 ? 50u : S == 2 ? 28u : S == 4 ? 14u : 8u)'),
 ('App/h3f_app.inc', '(S == 1 ? 94u : 131u)', '(S == 1 ? 94u : S == 2 ? 100u : S == 4 ? 113u : 131u)'),
]
for f, a, b in R:
    p = B / f; s = p.read_text(); n = s.count(a)
    if n != 1: sys.exit(f'{f}: {n} matches for {a[:60]!r}')
    p.write_text(s.replace(a, b))
print('workers_2_4: 6 replacements in', B)
