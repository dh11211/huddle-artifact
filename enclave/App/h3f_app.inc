/* the fetch runs before the merge; the merge returns the answer and ends the query. */
/* app: replays a state file through the built update and boundary, phase by phase.
 *   app ENC h3f S n D0 L STATE OUT QPER SEED [TRACE_OUT]
 * OUT.csv: one row per boundary (ms per phase, counts); OUT.upd.csv: per update, ms; OUT.read.csv: paired reads. QPER reads per epoch
 * at W = 10 and the state's F, as in grid 2. TRACE_OUT (H3B_TRACE build): one record per operation. Events go to OUT.ev in an
 * F_EVENTS build. Timed work holds /timing.lock.
 * H3U_DEPLOY=1 runs a build without F_TEST: it first checks that every test entry point refuses, then replays with no test call.
 * ecall_f_coh takes each cohort's members with records. */
#include <unordered_map>
#include <atomic>
#define H3Y_SETUP_A_ABI_ONLY 1
#include "setup_a.h"
#undef H3Y_SETUP_A_ABI_ONLY
static double g_ph_t0; static int g_ph_cur; static double g_ph_ms[16];
void ocall_f_phase(int ph) { double t = now_s(); if (g_ph_cur) g_ph_ms[g_ph_cur] += (t - g_ph_t0) * 1e3; g_ph_cur = ph == 13 ? 0 : ph; g_ph_t0 = t; }
static std::function<void()> g_f_on_yield;
void ocall_f_yield(void) { if (g_f_on_yield) g_f_on_yield(); }
static FILE *g_evf;
void ocall_f_event(uint32_t t, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, uint32_t g, uint32_t h) {
    if (!g_evf) return;
    switch (t) {
        case 'B': fprintf(g_evf, "B %u %u\n", a, b); break;
        case 'C': case 'M': fprintf(g_evf, "%c %u %u %u\n", (char)t, a, b, c); break;
        case 'E': fprintf(g_evf, "E %u %u %u\n", a, b, c); break;
        case 'G': fprintf(g_evf, "G %u %u %u %u %u %u %u %u\n", a, b, c, d, e, f, g, h); break;
        default: fprintf(g_evf, "%c %u\n", (char)t, a);
    }
}
/* the setup and pass trace (H3B_TRACE builds, H3Z_SETUP_TRACE=path): records {op, tag, a, count} then count uint64 node accesses, as
 * TRACE_OUT, gzip-compressed. Tags: 6 setup (a: 0 load, 1 payload placement, 2 R rows, 3 close, 4 after the pass), 7 pass (a: shard q,
 * or 100 for the payload tree), 4 a probe read of entity a (H3Z_PROBE=M, in OUT.probe.bin, uncompressed, query-trace format). */
static FILE *g_zf; static std::vector<uint64_t> g_ztb; static uint32_t g_zop;
static void z_drain(FILE *f, uint32_t tag, uint32_t a) {
    if (!f) return;
    uint32_t cnt = 0; ecall_h3b_trace(g_eid, &cnt, 1, g_ztb.data(), (uint32_t)g_ztb.size());
    if (cnt == UINT32_MAX) { fprintf(stderr, "Z_TRACE_FULL tag=%u a=%u\n", tag, a); exit(8); }
    uint32_t hdr[4] = {g_zop++, tag, a, cnt}; fwrite(hdr, 4, 4, f); fwrite(g_ztb.data(), 8, cnt, f);
}
static const char *PHN[] = {"", "tagsort", "pending", "counters", "catch", "wsort", "select", "lists", "fate", "extract", "stagesort", "compact", "lanes"};
static int mode_h3f(int argc, char **argv) {
    uint32_t S = atoi(argv[3]), n = atoi(argv[4]), D0 = atoi(argv[5]), L = atoi(argv[6]);
    const char *state = argv[7]; std::string out = argv[8]; uint32_t qper = atoi(argv[9]); uint64_t x = strtoull(argv[10], 0, 10) | 1;
    const char *trace_out = argc > 11 ? argv[11] : nullptr;
    if (getenv("H3Z_SETUP_TRACE")) {
        g_zf = popen((std::string("gzip -1 > ") + getenv("H3Z_SETUP_TRACE")).c_str(), "w");
        if (!g_zf) { perror("H3Z_SETUP_TRACE"); return 2; }
        g_ztb.resize(1u << 25);
        uint32_t z0; ecall_h3b_trace(g_eid, &z0, 1, nullptr, 0);
    }
    FILE *f = fopen(state, "rb"); if (!f) { perror("state"); return 2; }
    std::vector<uint32_t> h(16); if (fread(h.data(), 4, 16, f) != 16) return 2;
    uint32_t nU = h[1], ncoh = h[2], ntops = h[3], k0 = h[4], N = h[5], C = h[6], alpha = h[7], split = h[8], nR = h[9], nwin = h[10], nupd = h[11], bump = h[12], nlist = h[13];
    auto rd = [&](size_t c) { std::vector<uint32_t> v(c); if (c && fread(v.data(), 4, c, f) != c) { fprintf(stderr, "short state\n"); exit(2); } return v; };
    auto tops = rd(ntops), st = rd(nU), p = rd(nU), w = rd(nU), sz = rd(nU), co = rd(nU), cw = rd(ncoh), cm = rd(ncoh), cl = rd(ncoh), ll = rd(nlist), win = rd(4 * (size_t)nwin), R = rd(4 * (size_t)nR), upd = rd(2 * (size_t)nupd);
    fclose(f);
#ifdef T_LME
    const char *lme_dir = getenv("LME_DIR"), *lme_out = getenv("LME_OUT");
    std::vector<uint32_t> lme_first;
    std::vector<uint8_t> lme_img, lme_q, lme_lut;
    std::vector<int16_t> lme_cb;
    if (lme_dir) {
        if (!lme_out || nupd || nwin || EVAL_K != 10u) { fprintf(stderr, "LME requires LME_OUT, K=10 and a no-update state\n"); return 2; }   /* R rows allowed */
        auto read_exact = [&](const std::string &path, void *dst, size_t bytes) {
            FILE *in = fopen(path.c_str(), "rb");
            if (!in) { perror(path.c_str()); exit(2); }
            if (fread(dst, 1, bytes, in) != bytes || fgetc(in) != EOF || ferror(in)) {
                fprintf(stderr, "LME wrong length/read error: %s\n", path.c_str()); exit(2);
            }
            fclose(in);
        };
        /* make_lme_state.py writes this native-u32 companion, including the terminal offset. */
        lme_first.resize((size_t)nU + 1u);
        read_exact(std::string(state) + ".first.u32", lme_first.data(), lme_first.size() * 4u);
        if (lme_first[0] != 0u) return 2;
        for (uint32_t e = 0; e < nU; e++)
            if (lme_first[e + 1u] < lme_first[e] || lme_first[e + 1u] - lme_first[e] != sz[e]) return 2;
        {   /* records q >= p of a history are its R rows, each once, in order */
            std::vector<uint32_t> nr_e(nU, 0);
            for (uint32_t i = 0; i < nR; i++) { uint32_t e = R[4 * i], q = R[4 * i + 1];
                if (e >= nU || q != p[e] + nr_e[e] || q >= sz[e]) { fprintf(stderr, "LME R row %u does not continue its history\n", i); return 2; } nr_e[e]++; }
            for (uint32_t e = 0; e < nU; e++) if (nr_e[e] != (sz[e] > p[e] ? sz[e] - p[e] : 0u)) { fprintf(stderr, "LME entity %u: R rows %u\n", e, nr_e[e]); return 2; }
            fprintf(stderr, "LME_R rows=%u\n", nR); }
        size_t nr = lme_first[nU];
        std::vector<uint8_t> vec(nr * 768u), code(nr * 24u);
        auto path = [&](const char *name) { return std::string(lme_dir) + "/" + name; };
        read_exact(path("rec.i8"), vec.data(), vec.size());
        read_exact(path("code.u8"), code.data(), code.size());
        lme_img.resize(nr * 792u);
        for (size_t i = 0; i < nr; i++) {
            memcpy(lme_img.data() + i * 792u, vec.data() + i * 768u, 768u);
            memcpy(lme_img.data() + i * 792u + 768u, code.data() + i * 24u, 24u);
        }
        lme_cb.resize(48u * 16u * 16u); lme_q.resize((size_t)nU * 768u); lme_lut.resize((size_t)nU * 800u);
        read_exact(path("cb.i16"), lme_cb.data(), lme_cb.size() * 2u);
        for (int16_t v : lme_cb) if (v < -127 || v > 127) { fprintf(stderr, "LME cb.i16 exceeds ecall_t_pq_load range [-127,127]\n"); return 2; }
        read_exact(path("q.i8"), lme_q.data(), lme_q.size());
        read_exact(path("lut.u8"), lme_lut.data(), lme_lut.size());
    }
#endif
    const uint32_t DIRPER = 45, LISTPER = 230, NEWLIST = 60000u;
    uint32_t dirb = nU / DIRPER + 1, listb = nlist / LISTPER + ncoh + NEWLIST, F = C + N;
    uint32_t n0 = n / S + (n % S ? 1 : 0), dir_lo = n0 - dirb - listb - 8, list_lo = dir_lo + dirb, limit = (dir_lo - 8) * S;
    /* every run laid out again, each followed by its code blocks when it has more than rr blocks per shard (h3f.inc, t_asize) */
    const uint32_t TRR = getenv("H3T_RR") ? atoi(getenv("H3T_RR")) : (S == 1 ? 50u : 8u), TTHR = getenv("H3T_THR") ? atoi(getenv("H3T_THR")) : (S == 1 ? 94u : 131u);
    auto t_cm = [&](uint32_t pp) { return (pp + S - 1) / S; };
    auto t_has = [&](uint32_t pp) { return t_cm(pp) > TRR; };
    auto t_k = [&](uint32_t pp) { return (t_cm(pp) + 35) / 36; };
    auto t_asize = [&](uint32_t pp) { return t_has(pp) ? S * (t_cm(pp) + t_k(pp)) : pp; };
    uint64_t *cstamp = (uint64_t *)big_alloc((uint64_t)(n + S) * 8u);
    memset(cstamp, 0xff, (uint64_t)(n + S) * 8u);
    { uint64_t nb = 0, ncode = 0, nhas = 0;
      for (uint32_t e = 0; e < nU; e++) {
          st[e] = (uint32_t)nb;
          if (!p[e]) continue;
          if (t_has(p[e])) { nhas++;
              for (uint32_t xq = 0; xq < S; xq++) { uint32_t d = (xq + S - st[e] % S) % S, lo_r = (st[e] + d) / S;
                  for (uint32_t j = 0; j < t_k(p[e]); j++) { cstamp[(uint64_t)(lo_r + t_cm(p[e]) + j) * S + xq] = ((uint64_t)st[e] << 32) | p[e]; ncode++; } } }
          nb += t_asize(p[e]);
      }
      fprintf(stderr, "H3T rr=%u thr=%u relayout: run ids %llu (state %u), %llu runs with codes, %llu code blocks\n", TRR, TTHR, (unsigned long long)nb, bump, (unsigned long long)nhas, (unsigned long long)ncode);
      if (nb >= 0xFFFFFFFFull) return 2;
      bump = (uint32_t)nb; }
    fprintf(stderr, "H3F nU=%u cohorts=%u k=%u N=%u C=%u F=%u R=%u window=%u updates=%u run ids %u of %u; directory %u list %u blocks on shard 0\n", nU, ncoh, k0, N, C, F, nR, nwin, nupd, bump, limit, dirb, listb);
    if (bump + (uint64_t)(n >> 6) > limit) { fprintf(stderr, "H3F id space too small\n"); return 2; }
    uint8_t *dimg = (uint8_t *)big_alloc((uint64_t)dirb * 913u), *limg = (uint8_t *)big_alloc((uint64_t)listb * 920u);
    uint64_t *stamp = (uint64_t *)big_alloc((uint64_t)(n + S) * 8u);
    memset(limg, 0xff, (uint64_t)listb * 920u);
    for (uint64_t i = 0; i < (uint64_t)n + S; i++) stamp[i] = 0xFFFFFFFFull;
    for (uint32_t e = 0; e < nU; e++) {
        uint32_t en[5] = {st[e], p[e], w[e], sz[e], co[e]};
        memcpy(dimg + (uint64_t)(e / DIRPER) * 913u + 20u * (e % DIRPER), en, 20);
        uint32_t c = std::min(sz[e], p[e]);
        for (uint32_t q = 0; q < c; q++) stamp[st[e] + q] = ((uint64_t)q << 32) | e;
    }
    uint32_t lb = 0; uint64_t lp = 0; std::vector<uint32_t> cb(ncoh);
    for (uint32_t c = 0; c < ncoh; c++) { cb[c] = lb; memcpy(limg + (uint64_t)lb * 920u, &ll[lp], cl[c] * 4ull); lp += cl[c]; lb += (cl[c] + LISTPER - 1) / LISTPER; }
    uint8_t *recs = (uint8_t *)big_alloc((uint64_t)F * 937u), *rows = (uint8_t *)big_alloc((uint64_t)N * 48u);
    g_before_load = [&](uint32_t, uint32_t) {
#ifdef T_LME
        if (lme_dir) {
            int rc = 0;
            sgx_status_t s = ecall_t_pq_load(g_eid, &rc, lme_cb.data()); if (s || rc) die("lme_pq_load", s, rc);
            s = ecall_t_lme_image(g_eid, &rc, lme_img.data(), lme_first[nU], lme_first.data(), nU); if (s || rc) die("lme_image", s, rc);
        }
#endif
        { int rc = 0; sgx_status_t s = ecall_t_cfg(g_eid, &rc, TRR, TTHR, 0, cstamp); if (s || rc) die("t_cfg", s, rc); }
        int rc = 0; sgx_status_t s = ecall_f_init(g_eid, &rc, S, N, C, alpha, split, nU, ncoh, ntops, tops.data(), dir_lo, dirb, list_lo, listb, lb, limit, bump, k0, h[14], dimg, limg, stamp, recs, rows);
        if (s || rc) die("f_init", s, rc);
    };
    APlan ap = {2u,S,n0,D0,L,N,C,alpha,split,nU,ncoh,ntops,k0,h[14],TRR,TTHR,nwin,nR,dir_lo,dirb,list_lo,listb,lb,limit,bump,n+S,n};
    { int rc=0; sgx_status_t s=ecall_f_admit(g_eid,&rc,(const uint32_t *)&ap,27u); if(s || rc) die("admit",s,rc); }
    Store store = setup(S, n, D0, L);
    z_drain(g_zf, 6, 0);
    uint8_t *cip = nullptr; uint64_t cip_ch = 0;
    {   uint64_t nb = (F + 31) / 32, ch = (nb + BPC - 1) / BPC; cip_ch = ch;
        cip = (uint8_t *)big_alloc(ch * (BPC * RBLK + 64));
        int rc = 0; sgx_status_t s = ecall_r_init(g_eid, &rc, 0, cip, ch * (BPC * RBLK + 64), F, BPC); if (s || rc) die("rinit", s, rc);
        /* the second chunk bank, which each compaction rebuilds while queries read the first, then flips */
        uint8_t *cip1 = (uint8_t *)big_alloc(ch * (BPC * RBLK + 64));
        s = ecall_r_init(g_eid, &rc, 1, cip1, ch * (BPC * RBLK + 64), F, BPC); if (s || rc) die("rinit1", s, rc); }
    { uint32_t D = dpos(F); uint64_t by = ((2ull << D) - 1) * NODE_CT; double t0 = now_s(); int rc = 0;
      sgx_status_t s = ecall_h3c_rpay_alloc(g_eid, &rc, 0, F, (uint8_t *)big_alloc(by), by); if (s || rc < 0) die("rpay", s, rc);
      fprintf(stderr, "RPAY F=%u D=%u host=%.2fGB load %.1f s stash %d\n", F, D, by / 1e9, now_s() - t0, rc); }
    z_drain(g_zf, 6, 1);
    std::vector<uint32_t> cact(ncoh, 0);                 /* each cohort's members with records */
    for (uint32_t e = 0; e < nU; e++) if (sz[e] > 0 && co[e] < ncoh) cact[co[e]]++;
    for (uint32_t c = 0; c < ncoh; c++) { int rc; sgx_status_t s = ecall_f_coh(g_eid, &rc, c, cw[c], cm[c], cb[c], cl[c], cact[c]); if (s || rc) die("coh", s, rc); }
    for (uint32_t i = 0; i < nwin; i++) { int rc; sgx_status_t s = ecall_f_win(g_eid, &rc, win[4 * i], win[4 * i + 1], win[4 * i + 2], win[4 * i + 3]); if (s || rc) die("win", s, rc); }
    for (uint32_t i = 0; i < nR; i++) { int rc; sgx_status_t s = ecall_f_r(g_eid, &rc, i, R[4 * i], R[4 * i + 1], R[4 * i + 2], R[4 * i + 3]); if (s || rc) die("r", s, rc); }
    z_drain(g_zf, 6, 2);
    { int rc; sgx_status_t s = ecall_f_r_done(g_eid, &rc); if (s || rc) die("rdone", s, rc); }
    z_drain(g_zf, 6, 3);
    /* setup has closed; a query must be refused until the pass has ended */
    { uint32_t o4[4]; int rc = 0; sgx_status_t s = ecall_f_qdir(g_eid, &rc, 0, o4); bool refused = s == SGX_SUCCESS && rc != 0;
      fprintf(stderr, "Z_GATE query before the pass %s rc=%d\n", refused ? "refused" : "ADMITTED", rc); if (!refused) return 7; }
    /* the pass. Shards and the payload tree each in their own thread; with a setup trace, one at a time, drained after each chunk. */
    {   const bool zt = g_zf != nullptr; const uint32_t ZR = zt ? 8u : (1u << 20), ZP = zt ? 2048u : (1u << 20);
        std::vector<double> zs(S + 1, 0.0); std::atomic<uint64_t> zruns{0}, zblocks{0};
        auto zpass = [&](uint32_t q) { double a = now_s(); uint32_t r = 0;
            for (;;) { int rc = 0; sgx_status_t s = ecall_z_pass(g_eid, &rc, q, r, ZR); if (s || rc < 0) die("zpass", s, rc); if (!rc) break; r += rc; z_drain(g_zf, 7, q); }
            zruns += r; zs[q] = now_s() - a; };
        auto zpay = [&]() { double a = now_s(); uint32_t k = 0;
            for (;;) { int rc = 0; sgx_status_t s = ecall_z_pay(g_eid, &rc, k, ZP); if (s || rc < 0) die("zpay", s, rc); if (!rc) break; k += rc; z_drain(g_zf, 7, 100); }
            zblocks += k; zs[S] = now_s() - a; };
        double z0 = now_s();
        if (zt) { for (uint32_t q = 0; q < S; q++) zpass(q); zpay(); }
        else { std::vector<std::thread> th; for (uint32_t q = 0; q < S; q++) th.emplace_back([&, q] { pin(q); zpass(q); });
               th.emplace_back([&] { pin(S % 8); zpay(); }); for (auto &x : th) x.join(); }
        double zall = now_s() - z0;
        fprintf(stderr, "Z_PASS S=%u runs=%llu pay_blocks=%llu wall_s=%.3f", S, (unsigned long long)zruns.load(), (unsigned long long)zblocks.load(), zall);
        for (uint32_t q = 0; q < S; q++) fprintf(stderr, " shard%u_s=%.3f", q, zs[q]);
        fprintf(stderr, " pay_s=%.3f\n", zs[S]);
        int rc = 0; sgx_status_t s = ecall_z_done(g_eid, &rc); if (s || rc) die("zdone", s, rc);
        z_drain(g_zf, 6, 4);
        fprintf(stderr, "Z_DONE\n");
        int r1 = 0, r2 = 0, r3 = 0; ecall_z_pass(g_eid, &r1, 0, 0, 1); ecall_z_pay(g_eid, &r2, 0, 1); ecall_z_done(g_eid, &r3);   /* each refused once the store runs */
        fprintf(stderr, "Z_AFTER refused=%d of 3\n", (r1 == -9) + (r2 == -9) + (r3 == -9)); if (r1 != -9 || r2 != -9 || r3 != -9) return 7; }
    if (g_zf && getenv("H3Z_PROBE")) {                   /* the first reads after the pass, each one record of the query-trace format */
        FILE *fp = fopen((out + ".probe.bin").c_str(), "wb"); if (!fp) { perror("probe"); return 2; }
        std::vector<uint32_t> zids(1024); uint32_t M = std::min<uint32_t>(atoi(getenv("H3Z_PROBE")), nU);
        for (uint32_t e = 0; e < M; e++) {
            uint32_t o[4]; int rc = 0; sgx_status_t s = ecall_f_qdir(g_eid, &rc, e, o); if (s || rc) die("zqdir", s, rc);
            uint32_t W = o[2] > 216u * S ? 216u * S : o[2];
            ecall_h3b_query_vec(g_eid, x);
            for (uint32_t q = 0; q < S; q++) { int r2 = 0; s = o[3] ? ecall_t_codes(g_eid, &r2, q, x) : ecall_h3d_entity(g_eid, &r2, q, o[0], 0, W); if (s || r2) die("zread", s, r2); }
            if (o[3]) for (uint32_t q = 0; q < S; q++) { int r2 = 0; s = ecall_t_fetch(g_eid, &r2, q); if (s || r2) die("zfetch", s, r2); }
            for (uint32_t t = 0; t < S; t++) { int r2 = 0; s = ecall_r_scan(g_eid, &r2, 0, t, S, e, x); if (s || r2) die("zscan", s, r2); }
            s = ecall_f_rfetch(g_eid, &rc, zids.data(), EVAL_K, e); if (s || rc) die("zrfetch", s, rc);   /* the fetch before the merge */
            s = ecall_h3b_merge(g_eid, &rc, S, S, EVAL_K, zids.data()); if (s || rc) die("zmerge", s, rc);
            z_drain(fp, 4, e);
        }
        fclose(fp); fprintf(stderr, "Z_PROBE reads=%u\n", M);
    }
    if (g_zf) { uint32_t z0; ecall_h3b_trace(g_eid, &z0, 0, nullptr, 0); pclose(g_zf); g_zf = nullptr; }
    if (getenv("H3Z_SETUP_ONLY")) { fprintf(stderr, "SETUP_DONE\n"); return 0; }
    munmap(dimg, (uint64_t)dirb * 913u); munmap(limg, (uint64_t)listb * 920u); munmap(stamp, (uint64_t)(n + S) * 8u);
    munmap(cstamp, (uint64_t)(n + S) * 8u);
    const bool dep = getenv("H3U_DEPLOY") != nullptr;
#ifdef T_LME
    if (!lme_dir) {
#endif
    if (dep) {                                           /* the deployed build's test entry points, each refused */
        uint32_t ok = 0, n = 0, v32 = 0; uint64_t v64 = 0; int rc = 0; uint32_t o4[4];
        auto want = [&](bool refused, const char *w) { n++; if (refused) ok++; else fprintf(stderr, "DEPLOY_ACCEPTED %s\n", w); };
        ecall_f_verify(g_eid, &v32, 0, nullptr, nullptr, 0); want(v32 == UINT32_MAX, "verify");
        ecall_f_stat(g_eid, &v64, 17); want(v64 == UINT64_MAX, "stat 17");
        ecall_f_pay_check(g_eid, &v32, 1); want(v32 == UINT32_MAX, "pay_check");
        ecall_f_lane_check(g_eid, &v32); want(v32 == UINT32_MAX, "lane_check");
        ecall_f_replay_check(g_eid, &v32); want(v32 == 0, "replay_check");
        ecall_t_ref(g_eid, &v32, 0, 1); want(v32 == UINT32_MAX, "t_ref");
        ecall_t_pq_load(g_eid, &rc, nullptr); want(rc == -9, "t_pq_load");
        ecall_t_cfg(g_eid, &rc, TRR, TTHR, 2, nullptr); want(rc != 0, "force switch");
        ecall_h3b_mism(g_eid, &v64, 0); want(v64 == UINT64_MAX, "h3b_mism");
        ecall_h3c_rp_mism(g_eid, &v64); want(v64 == UINT64_MAX, "h3c_rp_mism");
        ecall_h3b_stash(g_eid, &v32, 0, 0); want(v32 == UINT32_MAX, "h3b_stash");
        ecall_h3c_dir(g_eid, &v64, 0, 0); want(v64 == UINT64_MAX, "h3c_dir");
        ecall_h3b_entity(g_eid, &rc, 0, 0, 1); want(rc == -9, "h3b_entity");
        ecall_h3c_move(g_eid, &rc, 0, 0, 1, 0, 1); want(rc == -9, "h3c_move");
        ecall_h3c_rfetch(g_eid, &rc, 0, 0, 1, 1); want(rc == -9, "h3c_rfetch");
        ecall_u_oram(g_eid, &rc, 0, 0, 0, 1); want(rc == 9, "u_oram (eval)");
        ecall_h3b_load(g_eid, &rc, 0); want(rc == -9, "load after setup");
        ecall_f_coh(g_eid, &rc, 0, 1, 1, 0, 0, 0); want(rc != 0, "cohort after setup");
        ecall_t_tamper(g_eid, &rc, 4, 0, 0); want(rc == -9, "t_tamper");
        ecall_f_qdir(g_eid, &rc, nU, o4); want(rc != 0, "query on an entity outside the directory");
        fprintf(stderr, "DEPLOY_CHECK refused=%u of %u\n", ok, n);
        if (n != 20u || ok != n) return 7;
    } else {
    { uint32_t c; ecall_f_replay_check(g_eid, &c); fprintf(stderr, "REPLAY_CHECK caught=%u of 2\n", c); if (c != 2) return 7; }
    { uint32_t bad; ecall_f_lane_check(g_eid, &bad); fprintf(stderr, "LANE_CHECK bad=%u\n", bad); if (bad) return 7; }
    if (!trace_out) { uint32_t bad; ecall_f_pay_check(g_eid, &bad, 1); fprintf(stderr, "PAY_CHECK bad=%u\n", bad); if (bad) return 7; }
    }
#ifdef T_LME
    }
#endif
    Pool *pool = S > 1 ? new Pool(S) : nullptr;
    g_evf = fopen((out + ".ev").c_str(), "w");
    FILE *fb = fopen((out + ".csv").c_str(), "w"), *fu = fopen((out + ".upd.csv").c_str(), "w"), *fr = fopen((out + ".read.csv").c_str(), "w");
    fprintf(fb, "k,ms_boundary,ms_select,ms_stage,ms_moves,ms_compact");
    for (int i = 1; i <= 12; i++) fprintf(fb, ",ph_%s", PHN[i]);
    fprintf(fb, ",moves,region_after,pe,wl,blocks,recs,dirops,listops,passes,ms_updates\n");
    fprintf(fu, "k,i,kind,ms_dir,ms_oram,ms_pay,ms_r,ms_total\n");
    fprintf(fr, "k,i,W,F,tt,ms_dir,ms_oram,ms_f2,ms_r,ms_merge,ms_fetch,ms_total\n");
    FILE *ft = trace_out ? fopen(trace_out, "wb") : nullptr;
    std::vector<uint64_t> tb(ft ? (1u << 22) : 0);
    uint32_t z, opi = 0;
    auto trace_on = [&]() { if (ft) ecall_h3b_trace(g_eid, &z, 1, nullptr, 0); };
    auto trace_off = [&](uint32_t tag, uint32_t a) { if (!ft) return; uint32_t cnt; ecall_h3b_trace(g_eid, &cnt, 0, tb.data(), (uint32_t)tb.size());
        if (cnt >= tb.size()) { fprintf(stderr, "TRACE_FULL\n"); exit(8); }
        uint32_t hdr[4] = {opi++, tag, a, cnt}; fwrite(hdr, 4, 4, ft); fwrite(tb.data(), 8, cnt, ft); };
    if (ft) ecall_h3b_trace(g_eid, &z, 0, nullptr, 0);
    std::vector<uint32_t> ids(1024);
    /* one read of entity e at its width, whatever its run: the directory read, then W accesses (full form) or the code blocks and the
     * second fetch (two-tier form), the scan of F slots, the merge, the payloads. The form is the enclave's, from W. */
    double rt[7];
    uint32_t g_olen = EVAL_K;
    auto one_read = [&](uint32_t e, uint32_t k, uint32_t i, bool record) {
        uint32_t o[4]; int rc = 0;
        double t0 = now_s();
        { sgx_status_t s = ecall_f_qdir(g_eid, &rc, e, o); if (s || rc) die("qdir", s, rc); }
        double t1 = now_s();
        uint32_t W = o[2] > 216u * S ? 216u * S : o[2], pp = 0;   /* the enclave holds the run; these arguments are ignored */
        ecall_h3b_query_vec(g_eid, x);
        double t2b;
        if (o[3]) {
            auto fc = [&](int q) { int r2 = 0; sgx_status_t s = ecall_t_codes(g_eid, &r2, q, x); if (s || r2) die("tcodes", s, r2); };
            if (pool) pool->run(fc); else fc(0);
            t2b = now_s();
            auto ff = [&](int q) { int r2 = 0; sgx_status_t s = ecall_t_fetch(g_eid, &r2, q); if (s || r2) die("tfetch", s, r2); };
            if (pool) pool->run(ff); else ff(0);
        } else {
            auto fq = [&](int q) { int r2 = 0; sgx_status_t s = ecall_h3d_entity(g_eid, &r2, q, o[0], pp, W); if (s || r2) die("fread", s, r2); };
            if (pool) pool->run(fq); else fq(0);
            t2b = now_s();
        }
        double t2 = now_s();
        auto rs = [&](int t) { int r2 = 0; sgx_status_t s = ecall_r_scan(g_eid, &r2, 0, t, S, e, x); if (s || r2) die("frscan", s, r2); };
        if (pool) pool->run(rs); else rs(0);
        double t3 = now_s();
        { sgx_status_t s = ecall_f_rfetch(g_eid, &rc, ids.data(), EVAL_K, e); if (s || rc) die("frfetch", s, rc); }   /* the fetch before the merge */
        double t4 = now_s();
        { sgx_status_t s = ecall_h3b_merge(g_eid, &rc, S, S, g_olen, ids.data()); if (s || rc) die("fmerge", s, rc); }
        double t5 = now_s();
        /* ms_merge is still the merge's time and ms_fetch the fetch's, now in the other order */
        rt[0] = (t1 - t0) * 1e3; rt[1] = (t2b - t1) * 1e3; rt[2] = (t2 - t2b) * 1e3; rt[3] = (t3 - t2) * 1e3; rt[4] = (t5 - t4) * 1e3; rt[5] = (t4 - t3) * 1e3; rt[6] = (t5 - t0) * 1e3;
        if (record) fprintf(fr, "%u,%u,%u,%u,%u,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", k, i, o[2], F, o[3], rt[0], rt[1], rt[2], rt[3], rt[4], rt[5], rt[6]);
    };
    auto t_force = [&](uint32_t force) { int rc = 0; sgx_status_t s = ecall_t_cfg(g_eid, &rc, TRR, TTHR, force, nullptr); if (s || rc) die("t_force", s, rc); };
#ifdef T_LME
    if (lme_dir) {
        FILE *layout = fopen((std::string(lme_out) + "/layout.csv").c_str(), "w");
        FILE *answers = fopen((std::string(lme_out) + "/answers.csv").c_str(), "w");
        if (!layout || !answers) { perror("LME_OUT"); return 2; }
        fprintf(layout, "ent,start,p,size\n");
        fprintf(answers, "rr,ent,id0,id1,id2,id3,id4,id5,id6,id7,id8,id9\n");
        for (uint32_t e = 0; e < nU; e++) {
            fprintf(layout, "%u,%u,%u,%u\n", e, st[e], p[e], sz[e]);
            int rc = 0; sgx_status_t s = ecall_t_lme_query(g_eid, &rc,
                reinterpret_cast<const int8_t *>(lme_q.data() + (size_t)e * 768u), lme_lut.data() + (size_t)e * 800u);
            if (s || rc) die("lme_query", s, rc);
            t_force(2); one_read(e, 0, 0, false);
            fprintf(answers, "%u,%u", TRR, e);
            for (uint32_t j = 0; j < 10u; j++) fprintf(answers, ",%u", ids[j]);
            fprintf(answers, "\n");
        }
        bool io_bad = ferror(layout) || ferror(answers);
        if (fclose(layout)) io_bad = true;
        if (fclose(answers)) io_bad = true;
        if (g_evf) { fclose(g_evf); g_evf = nullptr; }
        fclose(fb); fclose(fu); fclose(fr); if (ft) fclose(ft);
        delete pool;
        return io_bad ? 2 : 0;
    }
#endif
    /* before the replay: timed whole-read cells at the widths in H3T_CELLS, both forms on each sampled entity, in alternating order,
     * one seed per pair; then the reference check of the two-tier run part on H3T_REF entities. Untimed checks hold no lock. */
    if (getenv("H3T_CELLS") && !dep) {
        const uint32_t M = getenv("H3T_M") ? atoi(getenv("H3T_M")) : 16, REP = getenv("H3T_REP") ? atoi(getenv("H3T_REP")) : 6;
        FILE *fcell = fopen((out + ".cells.csv").c_str(), "w");
        fprintf(fcell, "W,ent,p,size,rep,form,ms_dir,ms_oram,ms_f2,ms_r,ms_merge,ms_fetch,ms_total\n");
        int fdc = lock_timing();
        char *dup = strdup(getenv("H3T_CELLS"));
        for (char *tok = strtok(dup, ","); tok; tok = strtok(NULL, ",")) {
            uint32_t Wc = atoi(tok);
            std::vector<uint32_t> full, any;
            for (uint32_t e = 0; e < nU; e++) if (w[e] == Wc) { any.push_back(e); if (p[e] == Wc && sz[e] >= Wc) full.push_back(e); }
            std::vector<uint32_t> &pick = full.size() >= M ? full : any;
            uint64_t xs2 = 0x5eed0000ull + Wc;
            for (size_t i = pick.size(); i > 1; i--) std::swap(pick[i - 1], pick[xs(&xs2) % i]);
            if (pick.size() > M) pick.resize(M);
            fprintf(stderr, "CELL W=%u entities %zu (full runs available %zu, any %zu)\n", Wc, pick.size(), full.size(), any.size());
            bool full_ok = Wc <= 216u * S;               /* one_read clamps the full read at 216 blocks per shard */
            for (uint32_t rep = 0; rep < REP; rep++)
                for (uint32_t e : pick) {
                    uint64_t seed = x;
                    for (int hh = 0; hh < 2; hh++) {
                        uint32_t form = ((rep + hh) & 1) ? 2 : 1;
                        if (form == 1 && !full_ok) continue;
                        t_force(form);
                        x = seed;
                        one_read(e, 0, 0, false);
                        fprintf(fcell, "%u,%u,%u,%u,%u,%u,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", Wc, e, p[e], sz[e], rep, form, rt[0], rt[1], rt[2], rt[3], rt[4], rt[5], rt[6]);
                    }
                    xs(&x);
                }
            fflush(fcell);
        }
        free(dup);
        flock(fdc, LOCK_UN); close(fdc);
        fclose(fcell);
        t_force(0);
    }
    /* Each candidate queried in the two-tier form, then its run part recomputed in the clear (ecall_t_ref). */
    auto ref_check = [&](const std::vector<uint32_t> &cand, uint32_t n_ent, const char *when) {
        uint64_t bad = 0, nq = 0, xr = 0x7e57ull, er0 = 0, er1 = 0; ecall_f_stat(g_eid, &er0, 23);
        for (uint32_t j = 0; j < n_ent && !cand.empty(); j++) {
            uint32_t e = cand[xs(&xr) % cand.size()];
            t_force(2);
            one_read(e, 0, 0, false);
            uint32_t b; ecall_t_ref(g_eid, &b, e, x); bad += b; nq++;
            xs(&x);
        }
        t_force(0);
        ecall_f_stat(g_eid, &er1, 23);
        fprintf(stderr, "TT_REF %s queries=%llu candidates=%zu bad=%llu r_queries=%llu\n", when, (unsigned long long)nq, cand.size(), (unsigned long long)bad, (unsigned long long)(er1 - er0));
        return bad;
    };
    const uint32_t NREF = getenv("H3T_REF") ? atoi(getenv("H3T_REF")) : 0;
    if (NREF && !trace_out && !dep) {
        std::vector<uint32_t> wide, hasc, small;
        for (uint32_t e = 0; e < nU; e++) { if (w[e] >= 32) wide.push_back(e); if (t_has(p[e])) hasc.push_back(e); else if (w[e] >= 4 && p[e] > 0) small.push_back(e); }
        std::vector<uint32_t> inr; for (uint32_t i = 0; i < nR; i++) if (inr.empty() || inr.back() != R[4 * i]) inr.push_back(R[4 * i]);
        if (ref_check(hasc, NREF, "before, runs with codes") + ref_check(wide, NREF, "before, W >= 32") + ref_check(small, NREF / 4 + 1, "before, runs without codes")
            + ref_check(inr, NREF, "before, entities with records in R")) return 6;
    }
    /* Every chance a query has inside a boundary is a point: after each directory or list access of selection, each stage batch, each
     * chunk of a move. A gap is the time between points with no query in it, so it is what a query arriving then would wait at most. With
     * H3G_QB=M every Mth point runs a query on an entity that was read just before the boundary, whose answer must be the same. */
    const uint32_t QB = getenv("H3G_QB") ? atoi(getenv("H3G_QB")) : 0, NSNAP = 32;
    struct GapS { uint64_t n; double sum, mx, sq; } gs[4];
    uint32_t cur_k = 0, snap_e[NSNAP], pt_i = 0; uint64_t snap_x[NSNAP]; std::vector<uint32_t> snap_ids(NSNAP * EVAL_K);
    uint64_t snap_checks = 0, snap_bad = 0, qb_n = 0; double qb_ms = 0, last_pt = 0; int cur_kind = 0;
    FILE *fg = fopen((out + ".gap.csv").c_str(), "w");
    fprintf(fg, "k,queries,ms_queries,n_sel,ms_sel,max_sel,sq_sel,n_stage,ms_stage,max_stage,sq_stage,n_move,ms_move,max_move,sq_move,ms_compact,n_cy,ms_cy,max_cy,sq_cy,cy_yields\n");
    auto point = [&](int kind) {
        double t = now_s(), g = (t - last_pt) * 1e3;
        GapS &s = gs[kind]; s.n++; s.sum += g; s.sq += g * g; if (g > s.mx) s.mx = g;
        if (QB && ++pt_i % QB == 0) {
            uint32_t j = (pt_i / QB) % NSNAP, e = snap_e[j];
            if (ft) trace_off(5, cur_k);
            trace_on();
            double q0 = now_s();
            uint64_t x_now = x; x = snap_x[j];                /* the same query vector as before the boundary */
            one_read(e, cur_k, 1000000u + pt_i, true);
            x = x_now;
            qb_ms += (now_s() - q0) * 1e3; qb_n++;
            trace_off(4, e);
            if (ft) trace_on();
            snap_checks++;
            if (memcmp(ids.data(), &snap_ids[j * EVAL_K], EVAL_K * 4u)) snap_bad++;
        }
        last_pt = now_s();
    };
    g_f_on_yield = [&]() { point(0); };
    int fd = lock_timing();
    double t_upd_sum = 0;
    const uint32_t RREF = getenv("H3E_RREF") ? atoi(getenv("H3E_RREF")) : 0;
    for (uint32_t i = 0; i < nupd; i++) {
        uint32_t k = k0 + i / N;
        if (RREF && !trace_out && !dep && N >= 2 && i % N == N / 2 && (i / N) % 10 == 5) {
            std::vector<uint32_t> cand; for (uint32_t j = i - N / 2; j < i; j++) cand.push_back(upd[2 * j]);
            uint64_t xsave = x; if (ref_check(cand, RREF, "mid-epoch, entities updated in this epoch")) return 6; x = xsave;
        }
        if (i % N == 0) {
            if (g_evf) fprintf(g_evf, "U %u\n", k);
            t_upd_sum = 0;
            for (uint32_t r = 0; r < qper; r++) {
                uint32_t e = (uint32_t)(xs(&x) % nU);
                trace_on(); one_read(e, k, r, r > 0); trace_off(4, e);
            }
            fflush(fr);
        }
        uint32_t e = upd[2 * i], qd = upd[2 * i + 1], kind = qd != 0xFFFFFFFFu, outq = 0;
        trace_on();
        double t0 = now_s();
        { int rc; sgx_status_t s = ecall_f_u_dir(g_eid, &rc, kind, e, kind ? qd : 0, ((uint64_t)e << 32) ^ i, &outq); if (s || rc) die("udir", s, rc); }
        double t1 = now_s();
        auto fo = [&](int q) { int rc; sgx_status_t s = ecall_f_u_oram(g_eid, &rc, q); if (s || rc) die("uoram", s, rc); };
        if (pool) pool->run(fo); else fo(0);
        double t2 = now_s(), t2p = t2;
        if (kind) {
            int rc; sgx_status_t s = ecall_f_del_tags(g_eid, &rc); if (s || rc) die("dtags", s, rc);
            s = ecall_f_u_pay(g_eid, &rc); if (s || rc) die("upay", s, rc);
            auto fd2 = [&](int t) { int r2; sgx_status_t s2 = ecall_f_del_pass(g_eid, &r2, t, S); if (s2 || r2) die("dpass", s2, r2); };
            if (pool) pool->run(fd2); else fd2(0);
            s = ecall_f_del_row(g_eid, &rc); if (s || rc) die("drow", s, rc);
        } else {
            int rc; sgx_status_t s = ecall_f_u_pay(g_eid, &rc); if (s || rc) die("upay", s, rc);
            t2p = now_s();
            s = ecall_f_u_r(g_eid, &rc); if (s || rc) die("ur", s, rc);
        }
        double t3 = now_s();
        if (ft) { uint64_t ir; ecall_f_stat(g_eid, &ir, 17); trace_off((kind ? 2u : 0u) + (ir ? 0u : 1u), e); }   /* 0 insert to the run, 1 to R, 2 delete in the run, 3 in R */
        t_upd_sum += (t3 - t0) * 1e3;
        fprintf(fu, "%u,%u,%u,%.4f,%.4f,%.4f,%.4f,%.4f\n", k, i, kind, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2p - t2) * 1e3, (t3 - t2p) * 1e3, (t3 - t0) * 1e3);
        if ((i + 1) % N == 0) {
            fflush(fu);
            /* the answers a query inside this boundary must give: half on entities just updated, half on any */
            for (uint32_t j = 0; j < NSNAP; j++) {
                snap_e[j] = j & 1 ? upd[2 * (i - (uint32_t)(xs(&x) % N))] : (uint32_t)(xs(&x) % nU);
                snap_x[j] = x;
                trace_on(); one_read(snap_e[j], k, 2000000u + j, true); trace_off(4, snap_e[j]);
                memcpy(&snap_ids[j * EVAL_K], ids.data(), EVAL_K * 4u);
            }
            memset(g_ph_ms, 0, sizeof(g_ph_ms)); g_ph_cur = 0;
            memset(gs, 0, sizeof(gs)); qb_n = 0; qb_ms = 0; pt_i = 0; cur_k = k;
            trace_on();
            double b0 = now_s();
            last_pt = b0;
            int nb = 0;
            { sgx_status_t s = ecall_f_b_select(g_eid, &nb); if (s || nb <= 0) die("select", s, nb); }
            point(0);
            double b1 = now_s(), tstage = 0, tmv = 0;
            uint32_t mi = 0;
            for (int b = 0; b < nb; b++) {
                double s0 = now_s(); int end = 0;
                { sgx_status_t s = ecall_f_b_stage(g_eid, &end, (uint32_t)b); if (s || end < 0) die("stage", s, end); }
                point(1);
                double s1 = now_s();
                tstage += s1 - s0;
                for (; mi < (uint32_t)end; mi++) {
                    std::atomic<int> more;
                    auto fm = [&](int q) { int rc; sgx_status_t s = ecall_f_b_move(g_eid, &rc, q, mi); if (s || (rc && rc != 2)) die("move", s, rc); if (rc == 2) more = 1; };
                    do { more = 0; if (pool) pool->run(fm); else fm(0); point(2); } while (more);
                    int rc; { sgx_status_t s = ecall_f_b_mdone(g_eid, &rc, mi); if (s || rc) die("mdone", s, rc); }
                }
                tmv += now_s() - s1;
            }
            double b2 = now_s();
            /* the compaction's yields are points of their own kind (3), counted apart from selection's; the last gap runs to its end */
            g_f_on_yield = [&]() { point(3); };
            { int rc; sgx_status_t s = ecall_f_b_compact(g_eid, &rc); if (s || rc) die("compact", s, rc); }
            g_f_on_yield = [&]() { point(0); };
            double b3 = now_s();
            { double g = (b3 - last_pt) * 1e3; GapS &s = gs[3]; s.n++; s.sum += g; s.sq += g * g; if (g > s.mx) s.mx = g; }
            trace_off(5, k);
            fprintf(fg, "%u,%llu,%.2f", k, (unsigned long long)qb_n, qb_ms);
            for (int g = 0; g < 3; g++) fprintf(fg, ",%llu,%.2f,%.3f,%.1f", (unsigned long long)gs[g].n, gs[g].sum, gs[g].mx, gs[g].sq);
            { uint64_t cyn = 0; if (!dep) ecall_f_stat(g_eid, &cyn, 21);
              fprintf(fg, ",%.2f,%llu,%.2f,%.3f,%.1f,%llu\n", (b3 - b2) * 1e3, (unsigned long long)gs[3].n, gs[3].sum, gs[3].mx, gs[3].sq, (unsigned long long)cyn); fflush(fg); }
            uint64_t mism = 0; if (!dep) ecall_f_stat(g_eid, &mism, 2); if (mism) { fprintf(stderr, "STAGE_MISMATCH k=%u\n", k); return 6; }
            auto stat = [&](uint32_t w) { uint64_t v; ecall_f_stat(g_eid, &v, w); return (unsigned long long)v; };
            fprintf(fb, "%u,%.2f,%.2f,%.2f,%.2f,%.2f", k, (b3 - b0) * 1e3, (b1 - b0) * 1e3, tstage * 1e3, tmv * 1e3, (b3 - b2) * 1e3);
            for (int ph = 1; ph <= 12; ph++) fprintf(fb, ",%.2f", g_ph_ms[ph]);
            fprintf(fb, ",%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.1f\n", stat(1), stat(0), stat(10), stat(8), stat(12), stat(13), stat(14), stat(15), stat(16), t_upd_sum);
            fflush(fb);
            uint32_t bad = 0; if (!dep) ecall_f_lane_check(g_eid, &bad); if (bad) { fprintf(stderr, "LANE_CHECK k=%u bad=%u\n", k, bad); return 7; }
            if (!ft && !dep) { ecall_f_pay_check(g_eid, &bad, 64); if (bad) { fprintf(stderr, "PAY_CHECK k=%u bad=%u\n", k, bad); return 7; } }
            fprintf(stderr, "BOUNDARY k=%u %.1f ms moves=%llu region=%llu\n", k, (b3 - b0) * 1e3, stat(1), stat(0));
        }
    }
    flock(fd, LOCK_UN); close(fd);
    if (NREF && !trace_out && !dep) {                    /* after the replay's inserts and moves wrote codes */
        std::vector<uint32_t> touched, wide; for (uint32_t i = 0; i < nupd; i++) { touched.push_back(upd[2 * i]); if (w[upd[2 * i]] >= 32) wide.push_back(upd[2 * i]); }
        if (ref_check(touched, NREF, "after, updated entities") + ref_check(wide, NREF, "after, updated entities of W >= 32 at the start")) return 6;
    }
    if (g_evf) fclose(g_evf);
    fclose(fb); fclose(fu); fclose(fr); fclose(fg); if (ft) fclose(ft);
    fprintf(stderr, "SNAPSHOT checks=%llu bad=%llu\n", (unsigned long long)snap_checks, (unsigned long long)snap_bad);
    { uint64_t op = 0; ecall_f_stat(g_eid, &op, 19); fprintf(stderr, "OLD_TABLE peak=%llu of %u\n", (unsigned long long)op, 1u << 19); }
    if (snap_bad) return 6;
    if (dep) { fprintf(stderr, "DEPLOY_DONE updates=%u snapshot_bad=%llu\n", nupd, (unsigned long long)snap_bad); delete pool; return 0; }
    check_mism(store);
    { uint64_t m; ecall_h3c_rp_mism(g_eid, &m); if (m) { fprintf(stderr, "RPAY_MISMATCH\n"); return 6; } }
    /* read-back: every entity updated in the replay and a sample of the rest */
    std::vector<uint32_t> chk; for (uint32_t i = 0; i < nupd; i += std::max<uint32_t>(1, nupd / 4000)) chk.push_back(upd[2 * i]);
    for (uint32_t i = 0; i < 1000; i++) chk.push_back((uint32_t)(xs(&x) % nU));
    std::unordered_map<uint32_t, std::vector<uint32_t>> dead;
    for (uint32_t i = 0; i < nupd; i++) if (upd[2 * i + 1] != 0xFFFFFFFFu) { dead[upd[2 * i]].push_back(upd[2 * i + 1]); chk.push_back(upd[2 * i]); }
    for (auto &d : dead) { std::sort(d.second.begin(), d.second.end()); d.second.erase(std::unique(d.second.begin(), d.second.end()), d.second.end()); }
    std::sort(chk.begin(), chk.end()); chk.erase(std::unique(chk.begin(), chk.end()), chk.end());
    uint64_t bad = 0;
    for (uint32_t e : chk) { uint32_t b, sq; auto it = dead.find(e); ecall_f_verify(g_eid, &b, e, &sq, it == dead.end() ? nullptr : it->second.data(), it == dead.end() ? 0u : (uint32_t)it->second.size()); bad += b; }
    fprintf(stderr, "VERIFY entities=%zu bad=%llu stash_peak=%u\n", chk.size(), (unsigned long long)bad, stash_peak(store));
    delete pool;
    return bad ? 6 : 0;
}
