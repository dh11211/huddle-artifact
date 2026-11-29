/* the query's fetch step comes before its merge, and the merge ends the query. */
/* native replay: h3f.inc with stand-ins for the ORAM and the cipher, on a state file from sim_state.py, printing the event
 * log for test_events.py and checking every entity afterwards. The stand-ins keep the block and seal semantics: a sealed
 * record must be opened under the version it was sealed with. Usage: native STATE S [events_out]; native STATE S --phase runs the ecalls
 * out of order, and each must be refused. */
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <set>
#ifndef F_TEST
#define F_TEST 1                                          /* the native harness is a test build: verify, stat and the force switch */
#endif
/* the stand-in reads no run and merges nothing, so its bounds are open; the entry test build (--entry) sets the enclave's */
#ifndef F_RUNMAX
#define F_RUNMAX 0xFFFFFFFFu
#endif
#ifndef F_MERGEMAX
#define F_MERGEMAX (1ull << 40)
#endif
#define F_RCAND 10ull
#define MAXS 7u
#define PADGID 0xFFFFFFFEu
#define HD_DATA_BLOCK_SIZE 921u
#define HD_FATAL(m) do { fprintf(stderr, "FATAL %s\n", m); exit(9); } while (0)
static inline uint64_t hd_cmp_eq(uint64_t a, uint64_t b) { return a == b; }
static inline uint64_t hd_cmp_ne(uint64_t a, uint64_t b) { return a != b; }
static inline uint64_t hd_cmp_a(uint64_t a, uint64_t b) { return a > b; }
static inline uint64_t hd_cmp_ae(uint64_t a, uint64_t b) { return a >= b; }
static inline void hd_cmov_u32(uint64_t c, uint32_t *d, uint32_t s) { if (c) *d = s; }
static inline void hd_cmov_u64(uint64_t c, uint64_t *d, uint64_t s) { if (c) *d = s; }
static inline void hd_cmov_buf(uint64_t c, void *d, const void *s, size_t n) { if (c) memcpy(d, s, n); }
static inline void hd_cswap_buf(uint64_t c, void *a, void *b, size_t n) { if (!c) return; uint8_t t[1024]; memcpy(t, a, n); memcpy(a, b, n); memcpy(b, t, n); }
#define F_TR(a, b, c) ((void)0)
struct FQStep { bool ok; int k; uint32_t b; uint64_t gen; FQStep(int k_, uint32_t b_); ~FQStep(); };
struct FSetupG { bool ok; explicit FSetupG(uint32_t allowed); ~FSetupG(); };
/* Hostile schedules: a host holding one call open at a point inside a step while it makes another. Sites 1 to 6 run the other call at
 * that point, by nesting. Sites 7 to 15 hold the call on its own thread at the point (Paused below) while the main thread makes
 * calls, then let it go: a schedule nesting cannot make, since the held call may resume after the others have returned. */
static void f_hook(int site);
#define F_HOOK(s) f_hook(s)
/* the interleaving search (--search): every F_PT() is a numbered pause point within a call; F_ADMIT checks the admitted ecall's guard
 * and its exclusion; writes to shared state must come from an admitted step; F_YIELDWIN marks selection's designed window for queries. */
static bool g_search, g_track, g_selyield;
static thread_local int t_tid = 1;
static thread_local int t_ptc;
static thread_local bool t_counting;
static void f_pt(void);
static void f_admit(int k, uint64_t a, uint64_t b);
static void f_shared(const char *what);
static void f_dirty(uint64_t key);
#define F_PT() f_pt()
#define F_ADMIT(k, a, b) f_admit((k), (uint64_t)(a), (uint64_t)(b))
#define F_YIELDWIN(x) (g_selyield = (x))
static void f_workdone(void);
#define F_WORKDONE() f_workdone()
static void ocall_f_yield(void);
static uint32_t g_f_F;
#define F_DBG(...) fprintf(stderr, __VA_ARGS__)
#ifdef F_NOWALK
#define F_WALKFATAL ((void)0)
#else
#define F_WALKFATAL HD_FATAL("h3f_walk_count")
#endif
#define F_EVENTS 1
static uint32_t g_S;
static inline uint32_t div_s(uint32_t x, uint32_t S) { return x / S; }
static inline uint32_t mod_s(uint32_t x, uint32_t S) { return x % S; }
#include "setup_a.h"
#include "record_pq.inc"
/* stand-ins: zero setup vector, sealed stored code; code writes keep the slot. */
static void t_setup_rec(uint32_t gid, uint8_t *out) { memset(out, 0, 921); memcpy(out, &gid, 4); rec_seal_code(out); }
static void t_code_one(uint32_t q, uint32_t target, uint64_t keep, uint32_t slot, const uint8_t *code);
typedef std::array<uint8_t, 921> Blk;
static std::unordered_map<uint64_t, Blk> g_store;
static uint32_t g_n;
static void f_setup_block(uint32_t q, uint32_t local, uint8_t *rec);
static Blk &blk(uint32_t q, uint32_t local) {
    uint64_t k = ((uint64_t)q << 32) | local;
    auto it = g_store.find(k);
    if (it != g_store.end()) return it->second;
    Blk b; b.fill(0);
    uint32_t g = local * g_S + q; t_setup_rec(g, b.data());
    f_setup_block(q, local, b.data());
    return g_store[k] = b;
}
typedef void (*FFn)(uint8_t *, void *);
static uint64_t g_blockops, g_wrops, g_rdops;
static void f_block(uint32_t local, FFn fn, void *ctx) { g_blockops++; f_shared("directory or list block"); Blk &b = blk(0, local); f_dirty(local); fn(b.data(), ctx); }
static uint32_t runlo(uint32_t q, uint32_t sg) { uint32_t S = g_S, r = sg % S, d = (q + S - r) % S; return (sg + d) / S; }
static void f_write_one(uint32_t q, uint32_t target, uint64_t in_run, const uint8_t *rec) {
    g_wrops++;
    uint32_t lo = runlo(q, target), g = lo * g_S + q;
    f_shared("record block");
    if (in_run && g == target) { Blk &b = blk(q, lo); f_dirty(((uint64_t)q << 32) | lo); uint32_t hdr = g; memcpy(b.data(), rec, 921); memcpy(b.data(), &hdr, 4); }
}
static void f_read_one(uint32_t target, uint8_t *out) { uint32_t q = target % g_S; memcpy(out, blk(q, runlo(q, target)).data(), 921); }
static void f_run_read(uint32_t q, uint32_t so, uint32_t, uint32_t u0, uint32_t co, uint8_t (*buf)[921]) {
    uint32_t lo = runlo(q, so);
    for (uint32_t u = 0; u < co; u++) { g_rdops++; memcpy(buf[u], blk(q, lo + u0 + u).data(), 921); }
}
static uint32_t g_wlo[MAXS];
static void f_wbegin(uint32_t q, uint32_t sn, uint32_t, uint32_t u0, uint32_t) { g_wlo[q] = runlo(q, sn) + u0; }
static uint32_t f_wgid(uint32_t q, uint32_t u) { return (g_wlo[q] + u) * g_S + q; }
static void f_wone(uint32_t q, uint32_t u, uint64_t keep, const uint8_t *rec) { g_wrops++; f_shared("move block"); if (keep) { Blk &b = blk(q, g_wlo[q] + u); f_dirty(((uint64_t)q << 32) | (g_wlo[q] + u)); memcpy(b.data(), rec, 921); } }
/* seals: copy plus the version, checked on open */
static int f_seal_rec(uint32_t dom, uint32_t idx, uint32_t ver, const uint8_t *in, uint32_t len, uint8_t *out) { f_shared("sealed slot of R or the buffer"); memcpy(out, in, len); uint32_t t[4] = {dom, idx, ver, 0x5a5a}; memcpy(out + len, t, 16); return 0; }
static int f_open_rec(uint32_t dom, uint32_t idx, uint32_t ver, const uint8_t *in, uint32_t len, uint8_t *out) { uint32_t t[4] = {dom, idx, ver, 0x5a5a}; if (memcmp(in + len, t, 16)) return 1; memcpy(out, in, len); return 0; }
static void f_fill(uint8_t *rec, uint64_t seed) { uint64_t x = seed | 1u; for (uint32_t k = 0; k + 8 <= 921; k += 8) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; memcpy(rec + k, &x, 8); } rec_seal_code(rec); }
static std::unordered_map<uint32_t, Blk> g_pay;
static uint64_t g_payops;
static void f_pay_write(uint32_t pid, uint64_t in, const uint8_t *rec) { g_payops++; f_shared("payload block"); if (in) memcpy(g_pay[pid].data(), rec, 921); }
static void f_pay_read(uint32_t pid, uint8_t *out) { memcpy(out, g_pay[pid].data(), 921); }
/* R's lanes (entity per slot) in two chunk banks, as the enclave keeps them. A chunk is sealed at its bank's next version under the
 * nonce (bank, chunk, version), which must never repeat under the key, and opens only at its bank's current version. Worker t's buffer
 * holds one chunk and a query's R scan of worker t reuses it, as g_rw[t].buf. Native chunks hold F_NBPC blocks of 32 slots (the enclave's
 * hold 64), so the small states have several chunks and a final partial one. */
#ifndef F_NBPC
#define F_NBPC 1u
#endif
#define NPER (32u * F_NBPC)
struct NBank { std::vector<uint32_t> lane, ver, sealv; };
static NBank g_bk[2];
static std::vector<uint32_t> g_wbuf[8];
static std::set<uint64_t> g_nonce;
static uint32_t g_nch;
static uint32_t f_live_bank(void);
static void nb_init(uint32_t F) {
    g_nch = (F + NPER - 1u) / NPER;
    for (NBank &b : g_bk) { b.lane.assign((size_t)g_nch * NPER, 0xFFFFFFFFu); b.ver.assign(g_nch, 0u); b.sealv.assign(g_nch, UINT32_MAX); }
    for (auto &w : g_wbuf) w.assign(NPER, 0u);
}
static void nb_get(uint32_t b, uint32_t c, uint32_t t) {
    if (c >= g_nch || g_bk[b].sealv[c] != g_bk[b].ver[c]) HD_FATAL("h3f_chunk_auth");
    memcpy(g_wbuf[t].data(), &g_bk[b].lane[(size_t)c * NPER], NPER * 4u);
}
static void nb_put(uint32_t b, uint32_t c, uint32_t t) {
    f_shared("chunk of R");
    NBank &k = g_bk[b];
    if (k.ver[c] == UINT32_MAX) HD_FATAL("h3v_chunk_version");
    k.ver[c]++;
    if (!g_nonce.insert(((uint64_t)b << 62) | ((uint64_t)c << 32) | k.ver[c]).second) HD_FATAL("nonce_reuse");
    memcpy(&k.lane[(size_t)c * NPER], g_wbuf[t].data(), NPER * 4u);
    k.sealv[c] = k.ver[c];
}
static bool f_banks_ready(void) { return g_nch && (uint64_t)g_nch * NPER >= g_f_F; }
static uint32_t f_lanes_per_chunk(void) { return NPER; }
static void f_bank_reset_versions(uint32_t b) { std::fill(g_bk[b].ver.begin(), g_bk[b].ver.end(), 0u); }
static void f_lane_write(uint32_t slot, const uint8_t *, uint32_t ent, uint64_t in_r) {
    uint32_t b = f_live_bank(), c = slot / NPER;
    nb_get(b, c, 0);
    if (in_r) g_wbuf[0][slot % NPER] = ent;
    nb_put(b, c, 0);
}
static void f_lanes_put(uint32_t b, uint32_t s, const uint8_t *, uint32_t ent, uint64_t live) {
    if (s % NPER == 0) std::fill(g_wbuf[0].begin(), g_wbuf[0].end(), 0xFFFFFFFFu);
    g_wbuf[0][s % NPER] = live ? ent : 0xFFFFFFFFu;
    if ((s + 1u) % NPER == 0 || s + 1u == g_f_F) nb_put(b, s / NPER, 0);
}
static void f_lanes_flush(uint32_t b) {
    for (uint32_t c = (g_f_F - 1u) / NPER + 1u; c < g_nch; c++) { std::fill(g_wbuf[0].begin(), g_wbuf[0].end(), 0xFFFFFFFFu); nb_put(b, c, 0); }
}
static int f_del_chunks(uint32_t t, uint32_t T, uint32_t hit) {
    uint32_t b = f_live_bank();
    for (uint32_t c = g_nch * t / T; c < g_nch * (t + 1u) / T; c++) {
        nb_get(b, c, t);
        for (uint32_t j = 0; j < NPER; j++) if (c * NPER + j == hit) g_wbuf[t][j] = 0xFFFFFFFFu;
        nb_put(b, c, t);
    }
    return 0;
}
/* the live lanes, for the checks */
static inline uint32_t nb_lane(uint32_t s) { return g_bk[f_live_bank()].lane[s]; }
static void cy_point(void);
#define F_CYPOINT() cy_point()
static FILE *g_ev;
static void f_event(uint32_t t, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, uint32_t g, uint32_t h) {
    if (!g_ev) return;
    switch (t) {
        case 'B': fprintf(g_ev, "B %u %u\n", a, b); break;
        case 'C': case 'M': fprintf(g_ev, "%c %u %u %u\n", (char)t, a, b, c); break;
        case 'E': fprintf(g_ev, "E %u %u %u\n", a, b, c); break;
        case 'G': fprintf(g_ev, "G %u %u %u %u %u %u %u %u\n", a, b, c, d, e, f, g, h); break;
        default: fprintf(g_ev, "%c %u\n", (char)t, a);
    }
}
static uint64_t g_ph[32];
static int g_cur_ph;                                      /* the phase the last FPH named */
#define FPH(x) (g_ph[x]++, g_cur_ph = (x))
static bool f_z_ready(void) { return true; }   /* the stand-in has no ORAM positions to refresh */
#include "h3f.inc"
static uint64_t g_codeops, g_codereal;
static void t_code_one(uint32_t q, uint32_t target, uint64_t keep, uint32_t slot, const uint8_t *code) {
    g_codeops++;
    f_shared("code block");
    uint32_t lo = runlo(q, target), g = lo * g_S + q;
    if (keep && g == target) { g_codereal++; Blk &b = blk(q, lo); f_dirty(((uint64_t)q << 32) | lo); t_code_store(b.data(), 1u, slot, code, (uint32_t)hd_cmp_eq(g_u.kind, 0u)); }
}
/* The snapshot check. Inside a boundary a query must see each entity as the boundary found it: the entry, and every record of the run. */
struct Snap { uint32_t start, p, w, size; };
static std::vector<Snap> g_snap;
static uint64_t g_snap_checks, g_snap_bad, g_snap_tick;
static void snap_take(uint32_t nU) {
    g_snap.resize(nU);
    for (uint32_t e = 0; e < nU; e++) { FDirCtx x; memset(&x, 0, sizeof(x)); x.op = OP_READ; FDirE o = f_dir(e, x); g_f.dirops--; g_snap[e] = {o.start, o.p, o.w, o.size}; }
}
static void snap_check(uint32_t e) {
    if (e >= g_snap.size()) return;
    uint32_t out[4]; const Snap &s = g_snap[e];
    if (ecall_f_qdir(e, out)) { fprintf(stderr, "SNAPSHOT query refused\n"); exit(9); }
    out[0] = g_q.start; out[1] = g_q.p;
    g_snap_checks++;
    uint64_t bad = out[0] != s.start || out[1] != s.p || out[2] != s.w;
    uint32_t c = std::min(s.size, out[1]);
    for (uint32_t q = 0; q < c; q++) { uint8_t r[921]; f_read_one(out[0] + q, r); uint32_t ee, qq; memcpy(&ee, r + 8, 4); memcpy(&qq, r + 12, 4); bad |= ee != e || qq != q; }
    g_snap_bad += bad;
    f_q_exit();
}
static void snap_point(void) {
    if (g_snap.empty()) return;
    if (++g_snap_tick % 8u) return;
    if (g_old_n) snap_check(g_old[g_old_n - 1].ent);
    if (g_old_n > 1) snap_check(g_old[(g_snap_tick * 2654435761u) % g_old_n].ent);
    snap_check((uint32_t)((g_snap_tick * 2654435761u) % g_snap.size()));
}
/* the snapshot check runs at selection's and the moves' points only, so its directory reads (which the reported
 * counts include) are the stand-ins'; a compaction yield runs cy_point's checks instead, whose counts are restored. */
static bool g_in_cy;
static void ocall_f_yield(void) { if (g_in_cy) { g_in_cy = false; return; } snap_point(); }
/* at every compaction yield (H3Y_CHECK set, replay mode), whole queries on every entity with records in R and on a spread of the
 * others, each answer against the one made before the boundary's selection (the compaction does not change it before the flip); every maintenance call the host could make here, a second compaction first, must be refused. The phase and
 * the yield's place are counted: slot and tag compaction, the lanes, and the last lanes yield, before the final (partial) chunk. */
#include "ans_check.inc"
static std::vector<Ans> g_apre;
static std::vector<uint32_t> g_achk;
static uint64_t g_cy_checks, g_cy_bad, g_cy_pts, g_cy_lanes, g_cy_final, g_cy_refused, g_cy_finalchecks;
static uint32_t g_lanes_seen;
static void cy_point(void) {
    g_in_cy = true;
    if (g_apre.empty()) return;
    g_cy_pts++;
    bool lanes = g_cur_ph == PH_LANES;
    if (lanes) { g_cy_lanes++; g_lanes_seen++; }
    bool fin = lanes && g_lanes_seen + 1u == (g_f.F + NPER - 1u) / NPER;     /* the next chunk is the last */
    if (fin) g_cy_final++;
    for (uint32_t e : g_achk) { g_cy_checks++; if (fin) g_cy_finalchecks++;
        if (ans_query(e) != g_apre[e]) { g_cy_bad++; if (getenv("H3Y_VERBOSE")) fprintf(stderr, "CY_BAD e=%u ph=%d lanes_yield=%u\n", e, g_cur_ph, g_lanes_seen); } }
    uint32_t o = 0, ref = 0, tries = 0;
    auto r = [&](int rc, int want) { tries++; ref += rc == want; };
    r(ecall_f_b_compact(), F_EPHASE); r(ecall_f_b_select(), -(int)F_EPHASE); r(ecall_f_b_stage(g_f.bnext), -(int)F_EPHASE);
    r(ecall_f_b_mdone(g_f.bmi), F_EPHASE); for (uint32_t q = 0; q < g_f.S; q++) r(ecall_f_b_move(q, g_f.bmi), F_EPHASE);
    r(ecall_f_u_dir(0, g_achk.empty() ? 0u : g_achk[0], 0, 7, &o), F_EPHASE); r(ecall_f_u_oram(0), F_EPHASE); r(ecall_f_u_pay(), F_EPHASE);
    if (ref != tries) { printf("H3Y_FAIL a maintenance call admitted at a compaction yield (%u of %u refused)\n", ref, tries); exit(5); }
    g_cy_refused += ref;
}
/* a call held at a site on its own thread. pz_start runs fn on a new thread that stops when it reaches site; it returns true once
 * the thread has stopped there, false if fn returned without reaching it (a site never reached fails the test). pz_resume lets the
 * thread go on and returns fn's value. Only one thread runs at a time, so the stand-ins need no locking. */
struct Paused { int site = 0, pt = -1; std::thread th; std::mutex m; std::condition_variable cv; bool hit = false, go = false, done = false; int rc = 0; };
static thread_local Paused *t_pz = nullptr;
static uint32_t g_pfired;                                 /* sites a held call has reached */
static void pause_point(int site) {
    Paused *P = t_pz;
    if (!P || P->site != site || P->hit) return;
    std::unique_lock<std::mutex> l(P->m);
    P->hit = true; g_pfired |= 1u << site; P->cv.notify_all();
    P->cv.wait(l, [P] { return P->go; });
}
static bool pz_start(Paused &P, int site, std::function<int()> fn) {
    P.site = site; P.hit = P.go = P.done = false;
    P.th = std::thread([&P, fn] { t_pz = &P; int r = fn(); t_pz = nullptr; std::lock_guard<std::mutex> g(P.m); P.rc = r; P.done = true; P.cv.notify_all(); });
    std::unique_lock<std::mutex> l(P.m);
    P.cv.wait(l, [&P] { return P.hit || P.done; });
    if (!P.hit) { l.unlock(); P.th.join(); }
    return P.hit;
}
static int pz_resume(Paused &P) { { std::lock_guard<std::mutex> g(P.m); P.go = true; P.cv.notify_all(); } P.th.join(); return P.rc; }
static int g_arm; static uint32_t g_cur, g_hchecks, g_hentity, g_fired;
static void f_hook(int site) {
    static const char *only = getenv("HOSTILE_ONLY");
    pause_point(site);
    if (t_counting && getenv("SEARCH_PTLOG")) fprintf(stderr, "PT site %d at point %d\n", site, t_ptc);
    f_pt();
    if (site != g_arm || t_pz) return;
    g_arm = 0;
    g_fired |= 1u << site;
    if (only && atoi(only) != site) return;
    int rc = 0; uint32_t o = 0; const char *w = "";
    switch (site) {
        case 1: rc = ecall_f_b_mdone(g_cur) != F_EPHASE; w = "mdone twice at once"; break;
        case 2: rc = ecall_f_b_compact() != F_EPHASE; w = "compaction twice at once"; break;
        case 3: rc = ecall_f_u_pay() != F_EPHASE || ecall_f_u_r() != F_EPHASE; w = "update's next step while a shard's write is open"; break;
        case 4: rc = ecall_f_b_stage(g_cur) != -(int)F_EPHASE; w = "stage twice at once"; break;
        case 5: rc = ecall_f_b_select() != -(int)F_EPHASE; w = "selection twice at once"; break;
        case 6: rc = f_q_enter() || ecall_f_u_dir(0, g_hentity, 0, 1, &o) != F_EPHASE; w = "query or second update during the directory step"; break;
        case 21: rc = ecall_f_b_compact() != F_EPHASE || ecall_f_b_select() != -(int)F_EPHASE || ecall_f_b_mdone(g_f.bmi) != F_EPHASE || ecall_f_b_move(0, g_f.bmi) != F_EPHASE ||
                      ecall_f_b_stage(g_f.bnext) != -(int)F_EPHASE || ecall_f_u_dir(0, g_hentity, 0, 1, &o) != F_EPHASE;
                 w = "a maintenance call (a second compaction first) at a compaction yield";
                 if (!rc) { if (!f_q_enter()) { printf("HOSTILE_WRONG a query refused at a compaction yield\n"); exit(6); } f_q_exit(); }
                 break;
    }
    g_hchecks++;
    if (rc) { printf("HOSTILE_UNREFUSED %s\n", w); exit(5); }
}

/* ---- the interleaving search (--search) ----
 * Every call the host can make, from a checkpoint state, is tried against every other: the first is held at each of its pause points
 * (F_PT, F_HOOK, and one inside its admitted body), the second runs to its end or its refusal (single hold), or is itself held at each of
 * its points while the first runs to its end (double hold); then whatever was held goes on. Each schedule runs in a forked child of the
 * checkpoint. Invariants:
 *  I1 at each admission (F_ADMIT) the ecall's own guard still holds on the state of that moment, and no call it excludes is admitted:
 *     queries against maintenance (except selection's designed yield), maintenance steps against each other (except one update's shard
 *     parts, one delete's passes and one move's shard parts), steps of two queries, and steps of one query out of prerequisite order;
 *  I2 every write to an ORAM block, a sealed slot, a chunk of R or the payload store comes from a call admitted at that moment;
 *  I3 once every call has returned and the open operation is finished honestly, the store equals the one of a serial order: neither, the
 *     first alone, the second alone, first then second, or second then first (for two single ecalls; a compound item is several host calls,
 *     between which the other may legitimately fall, so it is held to I1, I2 and I4 only);
 *  I4 when every call has returned no query step is counted in flight, and each done mask lies within its entry mask.
 * An abort (HD_FATAL) is a refusal, not a violation, and is reported by its message. */
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
/* One append-only completion receipt per forked schedule worker. Keep the fd open:
 * opening/closing a stream for every event distorts a million-schedule search.
 * No stdio buffer is inherited/flushed by a child that aborts through exit(). */
static void f_pid_done(pid_t pid, int status) {
    static int fd=-2;
    if(fd==-2) { const char *path=getenv("H3Y_PID_LOG");fd=path?open(path,O_WRONLY|O_CREAT|O_APPEND,0600):-1;if(path && fd<0){fputs("FATAL pid_log\n",stderr);_exit(8);} }
    if(fd<0)return;
    char row[160];int n=snprintf(row,sizeof(row),"{\"event\":\"search_exit\",\"pid\":%d,\"parent\":%d,\"status\":%d}\n",(int)pid,(int)getpid(),status);
    if(n<=0 || (size_t)n>=sizeof(row)) { fputs("FATAL pid_log\n",stderr);_exit(8); }
    int off=0;while(off<n) { ssize_t wrote=write(fd,row+off,(size_t)(n-off));if(wrote<0 && errno==EINTR)continue;if(wrote<=0){fputs("FATAL pid_log\n",stderr);_exit(8);}off+=(int)wrote; }
}

#include <unistd.h>
#include <string>
#include <map>
#include <set>
struct Act { int tid, k; uint64_t a, b, op; };
static std::vector<Act> g_acts;
static std::vector<std::string> g_viol;
static const char *AKN[] = {"", "u_dir", "u_oram", "u_pay", "u_r", "del_tags", "del_pass", "del_row", "select", "stage", "move", "mdone", "compact", "qdir", "query step"};
static void sviol(const char *m) { if (g_viol.size() < 6) g_viol.push_back(m); }
static int acls(int k) { return k <= 7 ? 0 : k <= 12 ? 1 : 2; }
static bool aconflict(const Act &x, const Act &y) {
    int cx = acls(x.k), cy = acls(y.k);
    if (cx == 2 || cy == 2) {
        if (cx != cy) { const Act &m = cx == 2 ? y : x; return !((m.k == 8 || m.k == 12) && g_selyield); }   /* and the compaction's */
        if (x.k == 13 || y.k == 13) return true;
        if (x.b != y.b) return true;
        int kx = (int)(x.a & 0xff), ky = (int)(y.a & 0xff); uint64_t bx = x.a >> 8, by = y.a >> 8;
        auto ex = [](int k) { return k == FQ_VEC || k == FQ_MERGE || k == FQ_FETCH; };
        if (ex(kx) || ex(ky)) return true;
        if ((kx == FQ_TC && ky == FQ_TF) || (kx == FQ_TF && ky == FQ_TC)) return bx == by;
        return kx == ky && bx == by;
    }
    if (cx != cy || x.op != y.op) return true;
    if (cx == 0) return !((x.k == 2 && y.k == 2 && x.a != y.a) || (x.k == 6 && y.k == 6 && x.a != y.a));
    return !(x.k == 10 && y.k == 10 && x.b == y.b && x.a != y.a);
}
static bool aguard(int k, uint64_t a, uint64_t b) {
    uint32_t uph = __atomic_load_n(&g_f.uph, __ATOMIC_SEQ_CST), all = f_allshards();
    bool q0 = !__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST);
    switch (k) {
        /* the guards hold what an admitted call relies on; a query's or a maintenance step's announcement (qact, mbusy) is not one, since
         * the other side reads it and refuses, and I1's exclusion covers admitted calls */
        case 1: return uph == UP_IDLE && !g_f.inb && g_f.pos < ((uint64_t)g_f.boundaries + 1u) * g_f.N;
        case 2: return uph == UP_DIR;
        case 3: return a == 0 ? uph == UP_DIR && f_all_op(&g_f.udone, g_f.pos) : uph == UP_TAGS;
        case 4: return uph == UP_PAY;
        case 5: return uph == UP_DIR && g_u.kind == 1u && f_all_op(&g_f.udone, g_f.pos);
        case 6: return uph == UP_DPAY;
        case 7: return uph == UP_DPAY && f_all_op(&g_f.ddone, g_f.pos);
        case 8: return uph == UP_IDLE && !g_f.inb && g_f.pos == ((uint64_t)g_f.boundaries + 1u) * g_f.N;
        case 9: return g_f.inb && a == g_f.bnext && g_f.bmi == (a ? g_batch_end[a - 1] : 0u);
        case 10: return g_f.inb && b == g_f.bmi && b < g_f.bend && !((g_f.mmask >> a) & 1u);
        case 11: return g_f.inb && a == g_f.bmi && g_f.mmask == all;
        case 12: return g_f.inb && g_f.bnext == g_f.nbatches && g_f.bmi == g_f.nmoves;
        case 13: return !q0 && uph == UP_IDLE && !g_qinfl;
        case 14: {
            int kk = (int)(a & 0xff); uint32_t bb = (uint32_t)(a >> 8); uint64_t gen = b;
            if (q0 || g_qready != gen) return false;
            switch (kk) {
                case FQ_VEC: return true;
                case FQ_ENT: return !g_q.tt && f_has(&g_q.vec_d, gen, 1u);
                case FQ_TC: return g_q.tt && f_has(&g_q.vec_d, gen, 1u);
                case FQ_TF: return g_q.tt && f_has(&g_q.edone, gen, 1ull << bb);
                case FQ_R: return f_has(&g_q.vec_d, gen, 1u);
                case FQ_FETCH: return f_has(&g_q.edone, gen, all) && f_has(&g_q.rdone, gen, all) && (!g_q.tt || f_has(&g_q.f2done, gen, all));
                case FQ_MERGE: return f_has(&g_q.f_d, gen, 1u);
            }
        }
    }
    return false;
}
static void f_admit(int k, uint64_t a, uint64_t b) {
    if (!g_search) { f_pt(); return; }                    /* the same points whether or not the search checks, so counts match */
    Act me{t_tid, k, a, b, k <= 7 ? g_f.pos : k <= 12 ? (uint64_t)g_f.boundaries : 0u};
    char m[200];
    if (!aguard(k, a, b)) { snprintf(m, sizeof(m), "I1 guard: %s(%llu,%llu) admitted when its guard no longer holds", AKN[k], (unsigned long long)a, (unsigned long long)b); sviol(m); }
    for (const Act &x : g_acts) if (x.tid != t_tid && aconflict(x, me)) { snprintf(m, sizeof(m), "I1 exclusion: %s admitted while %s of another call is admitted", AKN[k], AKN[x.k]); sviol(m); }
    g_acts.push_back(me);
    f_pt();                                               /* a point inside the admitted body */
}
static void f_shared(const char *what) {
    if (!g_search) return;
    const Act *mine = nullptr;
    for (const Act &x : g_acts) if (x.tid == t_tid) mine = &x;
    char m[200];
    if (!mine) { snprintf(m, sizeof(m), "I2 write: %s written by a call with no admitted step", what); sviol(m); return; }
    for (const Act &x : g_acts) if (x.tid != t_tid && aconflict(x, *mine)) { snprintf(m, sizeof(m), "I2 write: %s written by %s while %s is admitted", what, AKN[mine->k], AKN[x.k]); sviol(m); }
}
static void f_pt(void) {
    if (t_counting) { t_ptc++; return; }
    Paused *P = t_pz;
    if (!P || P->pt < 0) return;
    int i = t_ptc++;
    if (i != P->pt || P->hit) return;
    std::unique_lock<std::mutex> l(P->m);
    P->hit = true; P->cv.notify_all();
    P->cv.wait(l, [P] { return P->go; });
}
static void act_end(void);
static void f_workdone(void) { if (g_search) act_end(); }
static void act_end(void) { for (size_t i = g_acts.size(); i-- > 0;) if (g_acts[i].tid == t_tid) g_acts.erase(g_acts.begin() + (long)i); }
/* I3's state: the store's logical content. ORAM blocks enter as a change against their content at the checkpoint (f_dirty records it at the
 * first write), so blocks rewritten with their old content count as unchanged; seal versions and claims are not state. */
static std::unordered_map<uint64_t, uint64_t> g_orig;
static uint64_t hb(const void *p, size_t n, uint64_t h) { const uint8_t *c = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
static uint64_t hblk(uint64_t key, const Blk &b) { return hb(b.data(), 921, 1469598103934665603ull ^ (key * 0x9E3779B97F4A7C15ull)); }
static void f_dirty(uint64_t key) {
    if (!g_track || g_orig.count(key)) return;
    auto it = g_store.find(key);
    g_orig[key] = it == g_store.end() ? 0u : hblk(key, it->second);
}
static uint64_t st_digest(void) {
    uint64_t d = 0;
    for (auto &kv : g_orig) d += hblk(kv.first, g_store[kv.first]) - kv.second;
    uint64_t h = hb(&d, 8, 1469598103934665603ull);
    h = hb(g_tag, sizeof(FTag) * g_f.F, h);
    for (uint32_t i = 0; i < g_f.F; i++) { auto it = g_pay.find(i); if (it != g_pay.end()) h = hb(it->second.data(), 921, h ^ i); }
    { uint32_t b = f_live_bank(); h = hb(g_bk[b].lane.data(), 4u * g_f.F, h); h = hb(g_pid[b], 4u * g_f.F, h); h = hb(&b, 4u, h); }
    for (uint32_t s = 0; s < g_f.F; s++) h = hb(g_h_recs + (uint64_t)s * (F_REC + 16u), F_REC, h);
    for (uint32_t i = 0; i < g_f.N; i++) h = hb(g_h_rows + (uint64_t)i * (sizeof(FRowB) + 16u), sizeof(FRowB), h);
    uint64_t f[] = {g_f.pos, g_f.k, g_f.boundaries, (uint64_t)g_f.region, g_f.bump, g_f.wl, g_f.list_next, g_f.ncoh, g_f.inb, g_f.uph, g_f.qact, g_free_used};
    h = hb(f, sizeof(f), h);
    h = hb(g_coh, sizeof(FCoh) * g_f.ncoh, h);
    h = hb(g_win, sizeof(FWin) * g_f.wl, h);
    h = hb(g_free_head, sizeof(g_free_head), h);
    h = hb(g_free, sizeof(g_free[0]) * (g_free_used + 1u), h);
    return h;
}
/* The honest finish of whatever is open: the query closed, the update and the boundary run to their ends. 0 idle, 1 stalled, 2 a step
 * still counted in flight. */
static int finish(void) {
    if (__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST)) { if (g_qinfl) return 2; f_q_exit(); }
    for (int i = 0; i < 6 && g_f.uph != UP_IDLE; i++) {
        uint32_t ph = g_f.uph, S = g_f.S;
        if (ph == UP_DIR) { for (uint32_t q = 0; q < S; q++) ecall_f_u_oram(q);
            if (g_u.kind == 0) { ecall_f_u_pay(); ecall_f_u_r(); } else { ecall_f_del_tags(); ecall_f_u_pay(); for (uint32_t t = 0; t < S; t++) ecall_f_del_pass(t, S); ecall_f_del_row(); } }
        else if (ph == UP_TAGS) { ecall_f_u_pay(); for (uint32_t t = 0; t < S; t++) ecall_f_del_pass(t, S); ecall_f_del_row(); }
        else if (ph == UP_PAY) ecall_f_u_r();
        else if (ph == UP_DPAY) { for (uint32_t t = 0; t < S; t++) ecall_f_del_pass(t, S); ecall_f_del_row(); }
    }
    if (g_f.uph != UP_IDLE) return 1;
    for (int i = 0; g_f.inb && i < 100000; i++) {
        if (g_f.bmi < __atomic_load_n(&g_f.bend, __ATOMIC_SEQ_CST)) {
            for (uint32_t q = 0; q < g_f.S; q++) { int rc; do rc = ecall_f_b_move(q, g_f.bmi); while (rc == F_MORE); }
            if (ecall_f_b_mdone(g_f.bmi)) return 1;
        } else if (g_f.bnext < g_f.nbatches) { if (ecall_f_b_stage(g_f.bnext) < 0) return 1; }
        else if (ecall_f_b_compact()) return 1;
    }
    return g_f.inb ? 1 : 0;
}
static void i4_check(void) {
    char m[200];
    if (__atomic_load_n(&g_qinfl, __ATOMIC_SEQ_CST)) { snprintf(m, sizeof(m), "I4 in flight: %u query steps counted after every call returned", g_qinfl); sviol(m); }
    auto sub = [](uint64_t d, uint64_t e) { return (d >> F_QGS) != (e >> F_QGS) ? (d & 0xffu) != 0 : (d & ~e & 0xffu) != 0; };
    if (sub(g_q.vec_d, g_q.vec_e) || sub(g_q.edone, g_q.emask) || sub(g_q.rdone, g_q.rmask) || sub(g_q.f2done, g_q.f2mask) || sub(g_q.m_d, g_q.m_e) || sub(g_q.f_d, g_q.f_e)) sviol("I4 masks: a query step marked done without its entry claim");
    if (g_f.uph == UP_DIR && (g_f.udone & ~g_f.umask & 0xffu)) sviol("I4 masks: an update shard marked done without its entry claim");
    if (g_f.uph == UP_DPAY && (g_f.ddone & ~g_f.dmask & 0xffu)) sviol("I4 masks: a delete pass marked done without its entry claim");
}
typedef std::function<int(void)> Call;
struct Item { std::string name; Call fn; bool multi; };   /* multi: several host calls in a row, so I3 does not apply */
/* One call from a thread: its pause points counted from zero, its admitted steps ended when it returns. */
static int run_item(const Item &it) { t_ptc = 0; int rc = it.fn(); act_end(); return rc; }
static int g_jobs;
struct Job { int kind, a, b, p, r; int c = 0, pc = 0, f = 0; };   /* kind 0 count, 1 serial (mode in p), 2 single hold, 3 double hold,
                                                                     4 triple: f bit 0 the second held, bit 1 the third held, bit 2 and up
                                                                     the order in which the held calls are let go */
static std::string child_run(const std::vector<Item> &M, const Job &j) {
    char out[512]; std::string res;
    g_track = true; g_arm = 0;
    if (j.kind == 0) { t_counting = true; t_ptc = 0; int rc = M[j.a].fn(); t_counting = false; act_end(); snprintf(out, sizeof(out), "C %d %d", t_ptc, rc); return out; }
    if (j.kind == 1) {
        int m = j.p, ra = 0, rb = 0;                      /* 0 neither, 1 a, 2 b, 3 a then b, 4 b then a */
        if (m == 1 || m == 3) ra = run_item(M[j.a]);
        if (m == 2 || m == 3 || m == 4) rb = run_item(M[j.b]);
        if (m == 4) ra = run_item(M[j.a]);
        int fin = finish();
        snprintf(out, sizeof(out), "S %d %d %d %016llx", ra, rb, fin, (unsigned long long)st_digest()); return out;
    }
    g_search = true;
    int ra = -1, rb = -1;
    Paused PA; PA.site = -1; PA.pt = j.p;
    const Item &A = M[j.a], &B = M[j.b];
    bool hitA = pz_start(PA, -1, [&A] { t_tid = 2; return run_item(A); });
    if (!hitA) return "X";                               /* the first ended before its point: counted wrongly, not a schedule */
    if (j.kind == 4) {                                   /* the first held at p; the second held at r or run whole; the third held at pc or run whole */
        const Item &C = M[j.c]; int rc3 = -1;
        Paused PB, PC; PB.site = PC.site = -1; PB.pt = j.r; PC.pt = j.pc;
        std::vector<Paused *> held{&PA};
        if (j.f & 1) { if (pz_start(PB, -1, [&B] { t_tid = 3; return run_item(B); })) held.push_back(&PB); else rb = PB.rc; }
        else { t_tid = 1; rb = run_item(B); }
        if (j.f & 2) { if (pz_start(PC, -1, [&C] { t_tid = 4; return run_item(C); })) held.push_back(&PC); else rc3 = PC.rc; }
        else { t_tid = 1; rc3 = run_item(C); }
        int perm = j.f >> 2;                                 /* a permutation of the held calls by its index */
        std::vector<Paused *> order;
        while (!held.empty()) { size_t i = (size_t)(perm % (int)held.size()); perm /= (int)held.size(); order.push_back(held[i]); held.erase(held.begin() + (long)i); }
        for (Paused *P : order) { int r = pz_resume(*P); if (P == &PA) ra = r; else if (P == &PB) rb = r; else rc3 = r; }
        (void)rc3;
    }
    else if (j.kind == 2) { t_tid = 1; rb = run_item(B); ra = pz_resume(PA); }
    else {
        Paused PB; PB.site = -1; PB.pt = j.r;
        bool hitB = pz_start(PB, -1, [&B] { t_tid = 3; return run_item(B); });
        ra = pz_resume(PA);
        rb = hitB ? pz_resume(PB) : PB.rc;
    }
    i4_check();
    g_search = false;
    int fin = finish();
    snprintf(out, sizeof(out), "R %d %d %d %016llx", ra, rb, fin, (unsigned long long)st_digest());
    res = out;
    for (auto &v : g_viol) res += " | " + v;
    return res;
}
/* The parent's pool: up to g_jobs children at once, each forked from the checkpoint, its stdout and stderr in one pipe. */
static void run_jobs(const std::vector<Item> &M, const std::vector<Job> &J, std::vector<std::string> &R) {
    R.assign(J.size(), std::string());
    std::map<pid_t, std::pair<size_t, int>> live;
    size_t next = 0;
    auto reap = [&](bool block) {
        int st; pid_t pid = waitpid(-1, &st, block ? 0 : WNOHANG);
        if (pid <= 0) return false;
        f_pid_done(pid,st);
        auto it = live.find(pid); if (it == live.end()) return true;
        std::string s; char buf[1024]; ssize_t n;
        while ((n = read(it->second.second, buf, sizeof(buf))) > 0) s.append(buf, (size_t)n);
        close(it->second.second);
        if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) { size_t f = s.find("FATAL"); s = "A " + (f != std::string::npos ? s.substr(f, s.find('\n', f) - f) : std::string("status ") + std::to_string(st)); }
        while (!s.empty() && s.back() == '\n') s.pop_back();
        R[it->second.first] = s; live.erase(it); return true;
    };
    while (next < J.size() || !live.empty()) {
        while (next < J.size() && (int)live.size() < g_jobs) {
            int fd[2]; if (pipe(fd)) { perror("pipe"); exit(3); }
            fflush(stdout); fflush(stderr);
            pid_t pid = fork();
            /* Every successful fork is recorded when waitpid reaps it. */
            if (pid == 0) {
                close(fd[0]); dup2(fd[1], 1); dup2(fd[1], 2); alarm(20);
                std::string s = child_run(M, J[next]); s += "\n";
                if (write(1, s.data(), s.size()) < 0) {}
                _exit(0);
            }
            close(fd[1]); live[pid] = {next, fd[0]}; next++;
        }
        reap(true);
    }
}

static void hcheck(bool admitted, const char *w) { g_hchecks++; if (admitted) { printf("HOSTILE_UNREFUSED %s\n", w); exit(5); } }
static void hneed(bool reached, int site) { if (!reached) { printf("HOSTILE_INCOMPLETE site %d never reached\n", site); exit(7); } }
static bool hact(int site) { static const char *only = getenv("HOSTILE_ONLY"); return !only || atoi(only) == site; }

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); if (!f) return 1;
    g_S = atoi(argv[2]);
    g_ev = argc > 3 && strncmp(argv[3], "--", 2) ? fopen(argv[3], "w") : NULL;   /* a mode flag is not an event file */
    std::vector<uint32_t> h(16); fread(h.data(), 4, 16, f);
    uint32_t nU = h[1], ncoh = h[2], ntops = h[3], k0 = h[4], N = h[5], C = h[6], alpha = h[7], split = h[8], nR = h[9], nwin = h[10], nupd = h[11], bump = h[12], nlist = h[13];
    auto rd = [&](size_t n) { std::vector<uint32_t> v(n); if (n) fread(v.data(), 4, n, f); return v; };
    auto tops = rd(ntops), st = rd(nU), p = rd(nU), w = rd(nU), sz = rd(nU), co = rd(nU), cw = rd(ncoh), cm = rd(ncoh), cl = rd(ncoh), ll = rd(nlist), win = rd(4 * nwin), R = rd(4 * nR), upd = rd(2 * nupd);
    /* the runs laid out again with their code blocks, as h3f_app.inc does */
    const uint32_t TRR = getenv("H3T_RR") ? atoi(getenv("H3T_RR")) : (g_S == 1 ? 50u : 8u);
    std::vector<uint64_t> cst;
    std::vector<std::pair<uint64_t, uint64_t>> marks;
    {   auto cmf = [&](uint32_t pp) { return (pp + g_S - 1) / g_S; };
        auto kf = [&](uint32_t pp) { return (cmf(pp) + 35) / 36; };
        uint64_t nb = 0;
        for (uint32_t e = 0; e < nU; e++) {
            st[e] = (uint32_t)nb;
            if (!p[e]) continue;
            bool has = cmf(p[e]) > TRR;
            if (has) for (uint32_t xq = 0; xq < g_S; xq++) { uint32_t d = (xq + g_S - st[e] % g_S) % g_S, lo_r = (st[e] + d) / g_S;
                for (uint32_t j = 0; j < kf(p[e]); j++) marks.push_back({(uint64_t)(lo_r + cmf(p[e]) + j) * g_S + xq, ((uint64_t)st[e] << 32) | p[e]}); }
            nb += has ? g_S * (cmf(p[e]) + kf(p[e])) : p[e];
        }
        bump = (uint32_t)nb;
    }
    /* the id space above the runs: directory, then member lists */
    uint32_t dirb = nU / F_DIRPER + 1, listb = nlist / F_LISTPER + ncoh + 4096, need = (bump + 1024u) * 4u;
    g_n = need + g_S * (dirb + listb);
    uint32_t n0 = g_n / g_S + 1, dir_lo = n0 - dirb - listb, list_lo = n0 - listb;
    cst.assign((uint64_t)n0 * g_S + g_S, UINT64_MAX);
    for (auto &m : marks) cst[m.first] = m.second;
    const bool hostile = argc > 3 && !strcmp(argv[3], "--hostile");
    std::vector<uint8_t> dimg((uint64_t)dirb * 913u, 0), limg((uint64_t)listb * 920u, 0xff);
    for (uint32_t e = 0; e < nU; e++) { uint32_t en[5] = {st[e], p[e], w[e], sz[e], co[e]}; memcpy(&dimg[(uint64_t)(e / F_DIRPER) * 913u + 20u * (e % F_DIRPER)], en, 20); }
    std::vector<uint64_t> stamp((uint64_t)n0 * g_S + g_S, ((uint64_t)0xFFFFFFFFu));
    for (uint32_t e = 0; e < nU; e++) for (uint32_t q = 0; q < std::min(sz[e], p[e]); q++) stamp[st[e] + q] = ((uint64_t)q << 32) | e;
    std::vector<uint8_t> recs((uint64_t)(C + N) * 937u), rows((uint64_t)N * 48u);
    nb_init(C + N);
    uint32_t lb = 0, lp = 0; std::vector<uint32_t> cb(ncoh);
    for (uint32_t c = 0; c < ncoh; c++) { cb[c] = lb; memcpy(&limg[(uint64_t)lb * 920u], &ll[lp], cl[c] * 4u); lp += cl[c]; lb += (cl[c] + F_LISTPER - 1) / F_LISTPER; }
    APlan ap = {2u,g_S,n0,1u,1u,N,C,alpha,split,nU,ncoh,ntops,k0,h[14],TRR,1u<<30,nwin,nR,dir_lo,dirb,list_lo,listb,lb,(dir_lo-8u)*g_S,bump,(uint32_t)stamp.size(),n0*g_S};
    while ((4ull << ap.D) < n0) ap.D++;
    if (ecall_f_admit((const uint32_t *)&ap,27u)) return 2;
    uintptr_t abase = 0x10000000000ull;
    for (uint32_t q=0; q<g_S; q++) {
        AControl ac; if (!ac.ok) return 2;
        uint64_t z0=a_nodes(ap.D)*(4ull*(8u+F_REC)+28u), z1=a_nodes(a_depth((n0+229u)/230u))*(4ull*(8u+F_REC)+28u);
        a_alloc(q,g_S,n0,ap.D,1u,(uint8_t *)abase,z0,(uint8_t *)(abase+z0),z1,nullptr,0u);
        abase += z0+z1+4096u; a_alloc_done(q);
    }
    auto native_storage = [&]() {
        for (uint32_t q=0; q<g_S; q++) {
            a_load(q);
            if(q==0u) {
                uint8_t rec[921]={};
                for(uint32_t i=0;i<dirb;i++) { memcpy(rec+8u,dimg.data()+(uint64_t)i*913u,913u);a_image_block(0,dir_lo+i,rec); }
                for(uint32_t i=0;i<listb;i++) { memcpy(rec,limg.data()+(uint64_t)i*920u,920u);a_image_block(0,list_lo+i,rec); }
            }
            a_loaded(q);
        }
        AControl ac; if (!ac.ok) return;
        uint64_t rb=((uint64_t)g_f.F+2047u)/2048u*(64u*928u+64u);
        for(uint32_t i=0;i<2;i++) { a_rinit(i,(uint8_t *)abase,rb,g_f.F,64u); abase+=rb+4096u; a_rready(i); }
        uint64_t pb=a_nodes(a_depth(g_f.F))*(4ull*(8u+F_REC)+28u);
        a_payload(0,g_f.F,(uint8_t *)abase,pb); a_payready();
    };
    auto init = [&]() { return ecall_f_init(g_S, N, C, alpha, split, nU, ncoh, ntops, tops.data(), dir_lo, dirb, list_lo, listb, lb, (dir_lo - 8) * g_S, bump, k0, h[14], dimg.data(), limg.data(), stamp.data(), recs.data(), rows.data()); };
    /* the entry checks, each a process of its own: --entry a7init | a7merge | main | ver_slot | ver_row.
     * Built with -DF_RUNMAX=216u -DF_MERGEMAX=1024u, the enclave's bounds. ENTRY_PASS, or ENTRY_UNREFUSED naming what went through. */
    if (argc > 4 && !strcmp(argv[3], "--entry")) {
        g_ev = NULL;
        std::string sub_ = argv[4];
        const uint32_t thr_ok = g_S == 1 ? 94u : 131u;
        auto unref = [](const char *w) { printf("ENTRY_UNREFUSED %s\n", w); exit(5); };
        if (sub_ == "a7init" || sub_ == "a7merge") {     /* a threshold whose full read or merge passes its bound */
            uint32_t thr = sub_ == "a7init" ? 216u * g_S + 2u : 7u * 140u + 1u;
            if (sub_ == "a7merge" && g_S != 7) { printf("ENTRY_SKIP a7merge needs S=7\n"); return 0; }
            g_a.p.threshold = thr;
            if (ecall_t_cfg(TRR, thr, 0, cst.data())) return 2;
            int rc = init();
            if (rc == 0) unref(sub_ == "a7init" ? "a threshold under which a full read passes 216 blocks per shard" : "a threshold under which the merge passes 1,024 inputs");
            printf("ENTRY_PASS %s refused rc=%d thr=%u S=%u\n", sub_.c_str(), rc, thr, g_S); return 0;
        }
        g_a.p.threshold = thr_ok;
        if (ecall_t_cfg(TRR, thr_ok, 0, cst.data())) return 2;
        if (sub_ == "main") {                            /* C + N past 32 bits */
            int rc = ecall_f_init(g_S, 32u, 0xfffffff0u, alpha, split, nU, ncoh, ntops, tops.data(), dir_lo, dirb, list_lo, listb, lb, (dir_lo - 8) * g_S, bump, k0, h[14],
                                  dimg.data(), limg.data(), stamp.data(), recs.data(), rows.data());
            if (rc == 0) unref("init with C = 0xfffffff0, N = 32, whose 32-bit sum is 16");
            printf("ENTRY sum32 refused rc=%d\n", rc);
        }
        if (init()) return 2;
        native_storage();
        std::vector<uint32_t> cact(ncoh, 0);
        for (uint32_t e = 0; e < nU; e++) if (sz[e] > 0 && co[e] < ncoh) cact[co[e]]++;
        for (uint32_t c = 0; c < ncoh; c++) ecall_f_coh(c, cw[c], cm[c], cb[c], cl[c], cact[c]);
        for (uint32_t i = 0; i < nwin; i++) ecall_f_win(win[4 * i], win[4 * i + 1], win[4 * i + 2], win[4 * i + 3]);
        if (sub_ == "main") {                            /* two callers at the window's last slot, the first held before it claims */
            uint32_t keep = g_f.wl;
            uint32_t aw=g_a.windows, apw=g_a.p.windows; g_a.windows=0u; g_a.p.windows=F_WMAX;
            uint32_t ak=g_f.k; g_f.k=k0+1u;
            g_f.wl = F_WMAX - 1u;
            Paused P; hneed(pz_start(P, 20, [&] { return ecall_f_win(1, sz[1], co[1], k0); }), 20);
            int rb = ecall_f_win(2, sz[2], co[2], k0);
            int ra = pz_resume(P);
            if (ra == 0 && rb == 0) unref("two window rows past the last slot");
            if (g_f.wl != F_WMAX) { printf("ENTRY_WRONG window count %u\n", g_f.wl); return 6; }
            printf("ENTRY winrace held=%d other=%d count=%u of %u\n", ra, rb, g_f.wl, F_WMAX);
            g_f.wl = keep;
            g_a.windows=aw; g_a.p.windows=apw; g_f.k=ak;
        }
        for (uint32_t i = 0; i < nR; i++) ecall_f_r(i, R[4 * i], R[4 * i + 1], R[4 * i + 2], R[4 * i + 3]);
        if (ecall_f_r_done()) return 2;
        if (sub_ == "ver_slot" || sub_ == "ver_row") {   /* a version at its limit; the next write must abort, not wrap to an old version */
            uint8_t rec[921]; memset(rec, 0, sizeof(rec));
            std::vector<uint8_t> old;
            if (sub_ == "ver_slot") {
                uint32_t v0 = g_rv[0]; old.assign(f_recp(0), f_recp(0) + 921u + 16u);
                g_rv[0] = UINT32_MAX;
                for (uint32_t k = 0; k <= v0; k++) f_rec_write(0, rec);   /* aborts at the first; a wrap comes back to v0 */
                memcpy(f_recp(0), old.data(), old.size());
                f_rec_read(0, rec);
                unref("a slot sealed at an earlier version opened after its version wrapped");
            } else {
                g_u.ent = 1; f_row();                    /* row 0 at version 1 */
                old.assign(g_h_rows, g_h_rows + sizeof(FRowB) + 16u);
                g_bv[0] = UINT32_MAX;
                for (uint32_t k = 0; k < 2; k++) { g_f.pos = 0; f_row(); }
                memcpy(g_h_rows, old.data(), old.size());
                uint8_t raw[sizeof(FRowB)];
                if (f_open_rec(0x5e3bd000u, 0, g_bv[0], g_h_rows, (uint32_t)sizeof(FRowB), raw)) { printf("ENTRY_WRONG the old row did not open\n"); return 6; }
                unref("a buffer row sealed at an earlier version opened after its version wrapped");
            }
        }
        if (sub_ == "main") {                            /* a forced full read past 216 blocks per shard, refused at the directory step */
            uint32_t ew = UINT32_MAX;
            for (uint32_t e = 0; e < nU; e++) if ((w[e] + g_S - 1u) / g_S > 216u) { ew = e; break; }
            if (ew == UINT32_MAX) { printf("ENTRY_WRONG no entity wider than 216 blocks per shard\n"); return 6; }
            if (ecall_t_cfg(TRR, thr_ok, 1, nullptr)) return 2;
            uint32_t o[4]; int rc = ecall_f_qdir(ew, o);
            if (rc == 0) unref("a full read of W past 216 blocks per shard (the clamp)");
            if (f_q_enter()) f_q_exit(); else { printf("ENTRY_WRONG the refused query left the store closed\n"); return 6; }
            printf("ENTRY a7 qdir W=%u refused rc=%d\n", w[ew], rc);
            printf("ENTRY_PASS main S=%u\n", g_S);
        }
        return 0;
    }
    if (hostile) {
        /* fault 5: init before rr is set is refused; a second configuration while the first is held inside it is refused */
        hcheck(init() == 0, "init before the configuration");
        Paused P; hneed(pz_start(P, 11, [&] { return ecall_t_cfg(TRR, 1u << 30, 0, cst.data()); }), 11);
        if (hact(11)) hcheck(ecall_t_cfg(TRR + 1u, 1u << 30, 0, cst.data()) == 0, "a second configuration while the first is inside it");
        if (pz_resume(P) || g_t.rr != TRR) { printf("HOSTILE_WRONG configuration rr=%u\n", g_t.rr); return 6; }
    } else if (ecall_t_cfg(TRR, 1u << 30, 0, cst.data())) return 2;
    if (init()) return 2;
    native_storage();
    if (hostile) hcheck(init() == 0, "init twice");
    std::vector<uint32_t> cact(ncoh, 0);                  /* each cohort's members with records */
    for (uint32_t e = 0; e < nU; e++) if (sz[e] > 0 && co[e] < ncoh) cact[co[e]]++;
    for (uint32_t c = 0; c < ncoh; c++) ecall_f_coh(c, cw[c], cm[c], cb[c], cl[c], cact[c]);
    for (uint32_t i = 0; i < nwin; i++) ecall_f_win(win[4 * i], win[4 * i + 1], win[4 * i + 2], win[4 * i + 3]);
    for (uint32_t i = 0; i < nR; i++) ecall_f_r(i, R[4 * i], R[4 * i + 1], R[4 * i + 2], R[4 * i + 3]);
    if (ecall_f_r_done()) return 2;
    if (hostile) {                                       /* setup is closed */
        hcheck(ecall_t_cfg(TRR + 1u, 1u << 30, 0, nullptr) == 0, "rr changed after setup");
        hcheck(ecall_t_cfg(TRR, 1u << 29, 0, nullptr) == 0, "threshold changed after setup");
        hcheck(ecall_t_cfg(TRR, 1u << 30, 0, cst.data()) == 0, "setup image given after setup");
        hcheck(init() == 0, "init after setup");
        hcheck(ecall_f_coh(0, cw[0], cm[0], cb[0], cl[0], 0) == 0, "a cohort written after setup");
        hcheck(ecall_f_win(0, 1, 0, 0) == 0, "a window row added after setup");
        hcheck(ecall_f_r(0, 0, 0, 0, 0) == 0, "an R record written after setup");
        hcheck(ecall_f_r_done() == 0, "setup closed twice");
    }
    uint64_t deletes = 0;
    std::vector<std::vector<uint32_t>> tomb(nU);
#define CK(x) do { int rc_ = (x); if (rc_ == F_EPHASE) { fprintf(stderr, "REFUSED %s\n", #x); return 8; } } while (0)
/* select and stage return a count or a move index, so 77 is an honest value there and only -77 is a refusal */
#define CKN(x) do { int rc_ = (x); if (rc_ == -(int)F_EPHASE) { fprintf(stderr, "REFUSED %s\n", #x); return 8; } } while (0)
    auto update = [&](uint32_t i) {
        uint32_t e = upd[2 * i], qd = upd[2 * i + 1], kind = qd != 0xFFFFFFFFu, out, rc = 0;
        rc |= ecall_f_u_dir(kind, e, kind ? qd : 0, ((uint64_t)e << 32) ^ i, &out);
        for (uint32_t q = 0; q < g_S; q++) rc |= ecall_f_u_oram(q);
        if (kind) { rc |= ecall_f_del_tags(); rc |= ecall_f_u_pay(); for (uint32_t t = 0; t < g_S; t++) rc |= ecall_f_del_pass(t, g_S); rc |= ecall_f_del_row(); deletes++; tomb[e].push_back(qd); }
        else { rc |= ecall_f_u_pay(); rc |= ecall_f_u_r(); }
        return rc;
    };
    if (hostile) {
        g_ev = NULL;
        uint32_t out = 0, e0 = upd[0], e1 = (upd[0] + 1u) % nU, q;
        auto qdone = [&](bool ok, const char *w) { hcheck(ok, w); };
        /* A query's steps out of order, and steps entered but not returned. */
        auto qmachine = [&]() {
            uint32_t o[4];
            if (ecall_f_qdir(e0, o)) exit(6);
            g_hchecks++; if (o[0] || o[1]) { printf("HOSTILE_UNREFUSED the run left the enclave\n"); exit(5); }
            { FQStep s(FQ_ENT, 0); qdone(s.ok, "read before the vector"); }
            { FQStep s(FQ_FETCH, 0); qdone(s.ok, "fetch before the reads"); }
            { FQStep s(FQ_MERGE, 0); qdone(s.ok, "merge before the fetch"); }
            { FQStep v(FQ_VEC, 0); if (!v.ok) exit(6); FQStep s(FQ_ENT, 0); qdone(s.ok, "read before the vector returned"); FQStep v2(FQ_VEC, 0); qdone(v2.ok, "vector twice"); }
            { FQStep e(FQ_ENT, 0); if (!e.ok) exit(6);
              FQStep e2(FQ_ENT, 0); qdone(e2.ok, "shard read twice");
              FQStep f(FQ_FETCH, 0); qdone(f.ok, "fetch while a read is open");
              FQStep m(FQ_MERGE, 0); qdone(m.ok, "merge while a read is open"); }
            for (uint32_t b = 1; b < g_S; b++) { FQStep e(FQ_ENT, b); if (!e.ok) exit(6); }
            { FQStep f(FQ_FETCH, 0); qdone(f.ok, "fetch before the R scans"); }
            for (uint32_t b = 0; b < g_S; b++) { FQStep r(FQ_R, b); if (!r.ok) exit(6); }
            { FQStep m(FQ_MERGE, 0); qdone(m.ok, "merge before the fetch, every read returned"); }
            { FQStep f(FQ_FETCH, 0); if (!f.ok) exit(6); FQStep m(FQ_MERGE, 0); qdone(m.ok, "merge while the fetch is open"); }
            { FQStep m(FQ_MERGE, 0); if (!m.ok) exit(6); FQStep m2(FQ_MERGE, 0); qdone(m2.ok, "merge twice"); FQStep f2(FQ_FETCH, 0); qdone(f2.ok, "fetch after the merge"); }
            f_q_exit();
        };
        /* one read's steps in order for form tt, as (kind, shard); qrun makes steps [from, to) one after another, each returned. */
        auto qsteps = [&](uint32_t tt) {
            std::vector<std::pair<int, uint32_t>> v; v.push_back({FQ_VEC, 0u});
            for (uint32_t b = 0; b < g_S; b++) v.push_back({tt ? FQ_TC : FQ_ENT, b});
            for (uint32_t b = 0; b < g_S; b++) v.push_back({FQ_R, b});
            if (tt) for (uint32_t b = 0; b < g_S; b++) v.push_back({FQ_TF, b});
            v.push_back({FQ_FETCH, 0u}); v.push_back({FQ_MERGE, 0u});
            return v;
        };
        auto qrun = [&](const std::vector<std::pair<int, uint32_t>> &v, size_t from, size_t to) {
            for (size_t i = from; i < to; i++) {
                FQStep s(v[i].first, v[i].second);
                if (!s.ok) { printf("HOSTILE_WRONG step %d on shard %u refused in order\n", v[i].first, v[i].second); exit(6); }
                if (v[i].first == FQ_MERGE) f_q_close(1u);       /* the merge ends its query */
            }
        };
        auto force = [&](uint32_t f) { if (ecall_t_cfg(TRR, 1u << 30, f, nullptr)) { printf("HOSTILE_WRONG force switch\n"); exit(6); } };
        /* fault 2: a step held between its checks and its claim while its query ends and the next opens. HOSTILE_QKIND=tt:k runs one. */
        auto straddle = [&](uint32_t tt, int k) {
            static const char *qk = getenv("HOSTILE_QKIND");
            if (qk) { unsigned a_ = 9, b_ = 99; sscanf(qk, "%u:%u", &a_, &b_); if (a_ != tt || (int)b_ != k) return; }
            force(tt ? 2u : 1u);
            uint32_t o[4];
            if (ecall_f_qdir(e0, o) || o[3] != tt) { printf("HOSTILE_WRONG query refused\n"); exit(6); }
            auto v = qsteps(tt); size_t at = 0;
            while (!(v[at].first == k && v[at].second == 0u)) at++;
            qrun(v, 0, at);
            Paused P; hneed(pz_start(P, 9, [k] { FQStep s(k, 0u); return s.ok ? 1 : 0; }), 9);
            qrun(v, at, v.size());                        /* the step itself from another call, then the rest: the query ends */
            if (ecall_f_qdir(e1, o)) { printf("HOSTILE_WRONG next query refused\n"); exit(6); }
            int adm = pz_resume(P);
            char w[128]; snprintf(w, sizeof(w), "a step (kind %d, form %u) checked in one query and admitted in the next", k, tt);
            if (hact(9)) qdone(adm, w);
            qrun(v, 0, v.size());                         /* the next query runs whole */
        };
        /* fault 2: a query held inside its directory step, before it is open to steps. */
        auto opening = [&]() {
            uint32_t o[4]; Paused P;
            hneed(pz_start(P, 10, [&] { return ecall_f_qdir(e0, o); }), 10);
            if (hact(10)) for (int k : {FQ_VEC, FQ_ENT, FQ_R, FQ_TC, FQ_MERGE, FQ_FETCH}) { FQStep s(k, 0u); qdone(s.ok, "a step admitted before its query's directory read is done"); }
            if (pz_resume(P)) exit(6);
            qrun(qsteps(o[3]), 0, qsteps(o[3]).size());
        };
        auto upd_rest = [&]() {                           /* an insert's steps after its directory step */
            for (uint32_t b = 0; b < g_S; b++) if (ecall_f_u_oram(b)) { printf("HOSTILE_WRONG update stalled\n"); exit(6); }
            if (ecall_f_u_pay() || ecall_f_u_r()) { printf("HOSTILE_WRONG update stalled\n"); exit(6); }
        };
        g_hentity = e0;
        g_arm = 6; if (ecall_f_u_dir(0, e0, 0, 1, &out)) return 6;
        for (q = 0; q + 1 < g_S; q++) if (ecall_f_u_oram(q)) return 6;
        g_arm = 3; if (ecall_f_u_oram(g_S - 1)) return 6;     /* the last shard open: every shard has entered */
        if (ecall_f_u_pay() || ecall_f_u_r()) return 6;
        uint32_t used = 1;                                /* updates made here, each in place of one of the replay's */
        /* fault 6: an insert held between clearing its masks and publishing its phase; then a delete of that record, held the same way */
        {   Paused P; uint32_t o8 = 0, qq = 0;
            hneed(pz_start(P, 8, [&] { return ecall_f_u_dir(0, e0, 0, 2, &o8); }), 8);
            if (hact(8)) for (uint32_t b = 0; b < g_S; b++) qdone(ecall_f_u_oram(b) != F_EPHASE, "a shard's write before its update's phase is published");
            if (pz_resume(P)) return 6;
            upd_rest(); used++;
            if (ecall_f_u_dir(1, e0, o8, 3, &qq)) return 6;
            for (uint32_t b = 0; b < g_S; b++) if (ecall_f_u_oram(b)) return 6;
            if (ecall_f_del_tags()) return 6;
            Paused P2; hneed(pz_start(P2, 14, [&] { return ecall_f_u_pay(); }), 14);
            if (hact(14)) for (uint32_t b = 0; b < g_S; b++) qdone(ecall_f_del_pass(b, g_S) != F_EPHASE, "a delete's pass before its phase is published");
            if (pz_resume(P2)) return 6;
            for (uint32_t b = 0; b < g_S; b++) if (ecall_f_del_pass(b, g_S)) { printf("HOSTILE_WRONG delete stalled\n"); return 6; }
            if (ecall_f_del_row()) { printf("HOSTILE_WRONG delete stalled\n"); return 6; }
            used++; }
        /* the search's V2: a shard part held between its check and its claim while its update ends and the next update's directory step
         * is held with its masks cleared and its phase not yet published; let go, the part must be refused. */
        {   uint32_t o11 = 0, o12 = 0;
            if (ecall_f_u_dir(0, e0, 0, 9, &o11)) return 6;
            Paused P; hneed(pz_start(P, 19, [] { return ecall_f_u_oram(0u); }), 19);
            if (!hact(19)) {                                  /* another site's run: the held part goes on within its own update */
                if (pz_resume(P)) return 6;
                for (uint32_t b = 1; b < g_S; b++) if (ecall_f_u_oram(b)) return 6;
                if (ecall_f_u_pay() || ecall_f_u_r()) return 6;
                used++;
                if (ecall_f_u_dir(0, e0, 0, 10, &o12)) return 6;
                upd_rest(); used++;
            } else {
            upd_rest(); used++;
            Paused Q; hneed(pz_start(Q, 8, [&] { return ecall_f_u_dir(0, e0, 0, 10, &o12); }), 8);
            int r = pz_resume(P);
            qdone(r != F_EPHASE, "a shard part held across its update's end and admitted in the next");
            if (pz_resume(Q)) return 6;
            upd_rest(); used++; } }
        /* a delete's pass held between its check and its claim while the delete ends and an insert reaches
         * its payload step; let go, it must be refused. */
        {   uint32_t o9 = 0, qq = 0;
            if (ecall_f_u_dir(0, e0, 0, 6, &o9)) return 6;
            upd_rest(); used++;
            if (ecall_f_u_dir(1, e0, o9, 7, &qq)) return 6;
            for (uint32_t b = 0; b < g_S; b++) if (ecall_f_u_oram(b)) return 6;
            if (ecall_f_del_tags() || ecall_f_u_pay()) return 6;
            Paused P; hneed(pz_start(P, 16, [] { return ecall_f_del_pass(0u, g_S); }), 16);
            for (uint32_t b = 0; b < g_S; b++) if (ecall_f_del_pass(b, g_S)) { printf("HOSTILE_WRONG delete stalled\n"); return 6; }
            if (ecall_f_del_row()) return 6;
            used++;
            uint32_t o10 = 0;
            if (ecall_f_u_dir(0, e0, 0, 8, &o10)) return 6;
            for (uint32_t b = 0; b < g_S; b++) if (ecall_f_u_oram(b)) return 6;
            if (ecall_f_u_pay()) return 6;
            int r = pz_resume(P);
            if (hact(16)) qdone(r != F_EPHASE, "a delete's pass held across the delete's end and admitted in an insert");
            if (ecall_f_u_r()) return 6;
            used++; }
        /* the query's entry against the directory step: the update held inside its exclusion, a query held between its two reads,
         * then the update let go to the end and the query after it. Not a nesting: the update resumes before the query does. */
        {   Paused A, B; uint32_t o3 = 0;
            hneed(pz_start(A, 15, [&] { return ecall_f_u_dir(0, e0, 0, 4, &o3); }), 15);
            hneed(pz_start(B, 12, [&] { return f_q_enter() ? 1 : 0; }), 12);
            if (pz_resume(A)) return 6;
            int adm = pz_resume(B);
            if (hact(12)) qdone(adm, "a query admitted while its update's shard writes are to come");
            else if (adm) f_q_exit();
            upd_rest(); used++; }
        /* fault 3: entities outside the directory, at every entry point that names one */
        {   uint32_t o4[4], qq, vs;
            for (uint32_t e : {nU, nU + 1u, F_DIRPER * (nU / F_DIRPER + 2u), 0xFFFFFFFFu}) {
                qdone(ecall_f_u_dir(0, e, 0, 5, &qq) != F_EPHASE, "an insert for an entity outside the directory");
                qdone(ecall_f_u_dir(1, e, 0, 5, &qq) != F_EPHASE, "a delete for an entity outside the directory");
                qdone(ecall_f_qdir(e, o4) != F_EPHASE, "a query on an entity outside the directory");
                qdone(ecall_f_verify(e, &vs, nullptr, 0) != UINT32_MAX, "a check on an entity outside the directory");
            } }
        /* fault 2: queries */
        qmachine();
        opening();
        for (int k : {FQ_VEC, FQ_ENT, FQ_R, FQ_MERGE, FQ_FETCH}) straddle(0u, k);
        for (int k : {FQ_VEC, FQ_TC, FQ_R, FQ_TF, FQ_MERGE, FQ_FETCH}) straddle(1u, k);
        /* a two-tier fetch held before its prerequisites in a full-form query; that query ends, and the next,
         * two-tier, is held in its directory step with its form written and its words not yet reset; the fetch let go must be refused. */
        {   force(1u);
            uint32_t o[4];
            if (ecall_f_qdir(e0, o) || o[3] != 0u) { printf("HOSTILE_WRONG query refused\n"); exit(6); }
            auto v = qsteps(0u); size_t at = 0;
            while (v[at].first != FQ_FETCH) at++;   /* the first step after the reads */
            qrun(v, 0, at);
            Paused P; hneed(pz_start(P, 17, [] { FQStep s(FQ_TF, 0u); return s.ok ? 1 : 0; }), 17);
            qrun(v, at, v.size());
            force(2u);
            uint32_t o2[4]; Paused Q; hneed(pz_start(Q, 18, [&] { return ecall_f_qdir(e1, o2); }), 18);
            int adm = pz_resume(P);
            if (hact(17)) qdone(adm, "a two-tier fetch held from a closed query admitted in the next query's directory step");
            if (pz_resume(Q)) exit(6);
            qrun(qsteps(1u), 0, qsteps(1u).size()); }
        force(0u);
        /* Boundaries until every site has been reached: a boundary may hold no move. A site never reached is a failed test, not a pass.
         * in the first batch with a move, the stage is held before extraction while every shard tries the batch's first move (fault 1);
         * after the first move's parts, one part is held between its checks while mdone is tried (mdone against a move). */
        uint32_t next = used, want = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 21);
        bool b7 = false, b13 = false, b21 = false;
        for (uint32_t k = 0; (g_fired & want) != want || !b7 || !b13 || !b21; k++) {
            if ((k + 1u) * N > nupd) { printf("HOSTILE_INCOMPLETE sites %x of %x, stage %d, move %d, compaction yield %d\n", g_fired, want, b7, b13, b21); return 7; }
            for (; next < (k + 1u) * N; next++) if (update(next)) return 6;
            qmachine();
            g_arm = 5; int nb = ecall_f_b_select();
            if (nb < 0) return 6;
            qmachine();
            uint32_t mi = 0;
            for (int b = 0; b < nb; b++) {
                int end;
                uint32_t first = b ? g_batch_end[b - 1] : 0u;
                if (!b7 && g_batch_end[b] > first) {
                    g_arm = 0; Paused P;
                    hneed(pz_start(P, 7, [b] { return ecall_f_b_stage((uint32_t)b); }), 7);
                    if (hact(7)) for (q = 0; q < g_S; q++) qdone(ecall_f_b_move(q, first) != F_EPHASE, "a move on a batch whose stage has not finished");
                    end = pz_resume(P); b7 = true;
                } else { g_arm = 4; g_cur = (uint32_t)b; end = ecall_f_b_stage((uint32_t)b); }
                if (end < 0) return 6;
                for (; mi < (uint32_t)end; mi++) {
                    for (q = 0; q < g_S; q++) { int rc; do rc = ecall_f_b_move(q, mi); while (rc == F_MORE); if (rc) return 6; }
                    if (!b13) {
                        Paused P; uint32_t mi_ = mi;
                        hneed(pz_start(P, 13, [mi_] { return ecall_f_b_move(0u, mi_); }), 13);
                        if (hact(13)) qdone(ecall_f_b_mdone(mi) != F_EPHASE, "mdone while a move part is between its checks");
                        int r = pz_resume(P);
                        qdone(r != F_EPHASE, "a move part repeated after its shard had finished");
                        b13 = true;
                    }
                    g_arm = 1; g_cur = mi;
                    if (ecall_f_b_mdone(mi)) return 6;
                }
            }
            qmachine();
            /* first the nesting at the compaction's entry; then the compaction held at its first yield on its own thread while the
             * host makes a whole query, its steps out of order, and every maintenance call (refused), then let go; then the nesting at a
             * yield. HOSTILE_CYOPEN=1: a query left open across the resume, which must abort. */
            if (!(g_fired & (1u << 2))) { g_arm = 2; if (ecall_f_b_compact()) return 6; }
            else if (!b21) {
                g_arm = 0; Paused P;
                hneed(pz_start(P, 21, [] { return ecall_f_b_compact(); }), 21);
                if (hact(21)) {
                    qmachine();
                    uint32_t o21 = 0;
                    qdone(ecall_f_b_compact() != F_EPHASE, "a second compaction while the first is held at a yield");
                    qdone(ecall_f_b_select() != -(int)F_EPHASE, "selection while the compaction is held at a yield");
                    qdone(ecall_f_b_stage(g_f.bnext) != -(int)F_EPHASE, "a stage while the compaction is held at a yield");
                    qdone(ecall_f_b_mdone(g_f.bmi) != F_EPHASE, "mdone while the compaction is held at a yield");
                    for (q = 0; q < g_S; q++) qdone(ecall_f_b_move(q, g_f.bmi) != F_EPHASE, "a move part while the compaction is held at a yield");
                    qdone(ecall_f_u_dir(0, e0, 0, 11, &o21) != F_EPHASE, "an update while the compaction is held at a yield");
                    if (getenv("HOSTILE_CYOPEN")) { uint32_t o[4]; if (ecall_f_qdir(e0, o)) { printf("HOSTILE_WRONG query refused at a yield\n"); return 6; } }
                }
                if (pz_resume(P)) return 6;
                b21 = true;
            } else { g_arm = 21; if (ecall_f_b_compact()) return 6; }
        }
        if (update(next)) return 6;
        uint32_t wantp = 1u << 21; for (int s = 7; s <= 19; s++) wantp |= 1u << s;
        if ((g_pfired & wantp) != wantp) { printf("HOSTILE_INCOMPLETE held sites %x of %x\n", g_pfired, wantp); return 7; }
        printf("HOSTILE_TEST PASS refused=%u sites=%x held=%x\n", g_hchecks, g_fired, g_pfired);
        return 0;
    }
    if (argc > 3 && !strcmp(argv[3], "--search")) {
        g_ev = NULL; g_arm = 0;
        g_jobs = getenv("SEARCH_JOBS") ? atoi(getenv("SEARCH_JOBS")) : 8;
        const bool dbl = !getenv("SEARCH_SINGLE");      /* the double hold too, unless SEARCH_SINGLE is set */
        const char *only = getenv("SEARCH_ONLY");       /* one checkpoint by name */
        uint32_t e0 = upd[0], e1 = (upd[0] + 1u) % nU, qdel = 0, S = g_S;
        auto force = [&](uint32_t f) { return ecall_t_cfg(TRR, 1u << 30, f, nullptr); };
        auto step = [](int k, uint32_t b) { FQStep s(k, b); F_PT(); return s.ok ? 0 : F_EPHASE; };
        auto merge = []() { FQStep s(FQ_MERGE, 0u); if (!s.ok) return F_EPHASE; F_PT(); f_q_close(1u); return 0; };   /* the merge ends the query */
        auto sub = [](const Call &c) { int rc = c(); act_end(); return rc; };
        /* the open query's remaining steps in order, each its own call */
        auto endq = [&]() {
            if (!__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST) || !g_qready) return 0;
            uint64_t g = g_qready; uint32_t tt = g_q.tt, all = f_allshards();
            if (!f_has(&g_q.vec_d, g, 1u)) sub([&] { return step(FQ_VEC, 0u); });
            for (uint32_t b = 0; b < S; b++) if (!f_has(&g_q.edone, g, 1u << b)) sub([&] { return step(tt ? FQ_TC : FQ_ENT, b); });
            for (uint32_t b = 0; b < S; b++) if (!f_has(&g_q.rdone, g, 1u << b)) sub([&] { return step(FQ_R, b); });
            if (tt) for (uint32_t b = 0; b < S; b++) if (!f_has(&g_q.f2done, g, 1u << b)) sub([&] { return step(FQ_TF, b); });
            if (!f_has(&g_q.f_d, g, 1u)) sub([&] { return step(FQ_FETCH, 0u); });
            (void)all;
            return sub(merge);
        };
        auto endupd = [&]() {
            for (int i = 0; i < 6 && g_f.uph != UP_IDLE; i++) {
                uint32_t ph = g_f.uph;
                if (ph == UP_DIR) { for (uint32_t q2 = 0; q2 < S; q2++) sub([&] { return ecall_f_u_oram(q2); });
                    if (g_u.kind == 0) { sub([] { return ecall_f_u_pay(); }); sub([] { return ecall_f_u_r(); }); }
                    else { sub([] { return ecall_f_del_tags(); }); sub([] { return ecall_f_u_pay(); }); for (uint32_t t2 = 0; t2 < S; t2++) sub([&] { return ecall_f_del_pass(t2, S); }); sub([] { return ecall_f_del_row(); }); } }
                else if (ph == UP_TAGS) { sub([] { return ecall_f_u_pay(); }); for (uint32_t t2 = 0; t2 < S; t2++) sub([&] { return ecall_f_del_pass(t2, S); }); sub([] { return ecall_f_del_row(); }); }
                else if (ph == UP_PAY) sub([] { return ecall_f_u_r(); });
                else if (ph == UP_DPAY) { for (uint32_t t2 = 0; t2 < S; t2++) sub([&] { return ecall_f_del_pass(t2, S); }); sub([] { return ecall_f_del_row(); }); }
            }
            return 0;
        };
        auto menu = [&]() {
            std::vector<Item> M;
            uint32_t bn = g_f.bnext, bm = g_f.bmi, L = S - 1u, qd = qdel;
            auto add = [&](std::string n, Call c) { for (auto &x : M) if (x.name == n) return; M.push_back({n, c, n.rfind("end ", 0) == 0}); };
            auto sh = [&](const char *n, uint32_t v) { return std::string(n) + std::to_string(v); };
            add("u_dir insert", [=] { uint32_t o; return ecall_f_u_dir(0, e0, 0, 101, &o); });
            add("u_dir delete", [=] { uint32_t o; return ecall_f_u_dir(1, e0, qd, 102, &o); });
            for (uint32_t q2 : {0u, L}) add(sh("u_oram ", q2), [=] { return ecall_f_u_oram(q2); });
            add("u_pay", [] { return ecall_f_u_pay(); });
            add("u_r", [] { return ecall_f_u_r(); });
            add("del_tags", [] { return ecall_f_del_tags(); });
            for (uint32_t q2 : {0u, L}) add(sh("del_pass ", q2), [=] { return ecall_f_del_pass(q2, S); });
            add("del_row", [] { return ecall_f_del_row(); });
            add("select", [] { int r = ecall_f_b_select(); return r < 0 ? r : 0; });
            add("stage", [=] { int r = ecall_f_b_stage(bn); return r < 0 ? r : 0; });
            for (uint32_t q2 : {0u, L}) add(sh("move ", q2), [=] { return ecall_f_b_move(q2, bm); });
            add("mdone", [=] { return ecall_f_b_mdone(bm); });
            add("compact", [] { return ecall_f_b_compact(); });
            add("qdir e0", [=] { uint32_t o[4]; return ecall_f_qdir(e0, o); });
            add("qdir e1", [=] { uint32_t o[4]; return ecall_f_qdir(e1, o); });
            add("vector", [=] { return step(FQ_VEC, 0u); });
            for (uint32_t q2 : {0u, L}) { add(sh("read ", q2), [=] { return step(FQ_ENT, q2); }); add(sh("R scan ", q2), [=] { return step(FQ_R, q2); });
                add(sh("codes ", q2), [=] { return step(FQ_TC, q2); }); add(sh("second fetch ", q2), [=] { return step(FQ_TF, q2); }); }
            add("merge", merge);                                /* the merge ends the query */
            add("payload fetch", [=] { return step(FQ_FETCH, 0u); });
            add("end query", endq);
            add("end query, query e1", [=] { endq(); uint32_t o[4]; return sub([&] { return ecall_f_qdir(e1, o); }); });
            add("end query, two-tier query e1", [=] { endq(); force(2); uint32_t o[4]; int r = sub([&] { return ecall_f_qdir(e1, o); }); force(0); return r; });
            add("end update", endupd);
            add("end update, insert to its payload step", [=] { endupd(); uint32_t o; sub([&] { return ecall_f_u_dir(0, e0, 0, 103, &o); });
                for (uint32_t q2 = 0; q2 < S; q2++) sub([&] { return ecall_f_u_oram(q2); }); return sub([] { return ecall_f_u_pay(); }); });
            add("end update, delete to its payload step", [=] { endupd(); uint32_t o; sub([&] { return ecall_f_u_dir(1, e0, qd, 104, &o); });
                for (uint32_t q2 = 0; q2 < S; q2++) sub([&] { return ecall_f_u_oram(q2); }); sub([] { return ecall_f_del_tags(); }); return sub([] { return ecall_f_u_pay(); }); });
            return M;
        };
        uint64_t tot_pairs = 0, tot_single = 0, tot_double = 0, tot_viol = 0, tot_stall = 0, tot_abort = 0, tot_i3 = 0;
        std::map<std::string, uint64_t> aborts;
        std::set<std::string> seen;
        const uint64_t TRIPLES = getenv("SEARCH_TRIPLES") ? strtoull(getenv("SEARCH_TRIPLES"), 0, 10) : 0;   /* --search with triples per checkpoint: the sampled triple hold */
        uint64_t rng = getenv("SEARCH_SEED") ? strtoull(getenv("SEARCH_SEED"), 0, 10) : 20261115ull;
        auto rnd = [&rng]() { uint64_t z = (rng += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); };
        uint64_t t3_drawn = 0, t3_span = 0, t3_viol = 0, t3_ab = 0, t3_fin = 0;
        auto explore = [&](const char *label) {
            if (only && strcmp(only, label)) return;
            std::vector<Item> M = menu();
            size_t n = M.size();
            if (TRIPLES) {                                   /* the sampled triple hold: uniform over calls and points, half the draws with a compound */
                std::vector<Job> J; std::vector<std::string> R;
                for (size_t a = 0; a < n; a++) J.push_back({0, (int)a, 0, 0, 0});
                run_jobs(M, J, R);
                std::vector<int> cnt(n, 0); std::vector<size_t> held_ok, comp;
                for (size_t a = 0; a < n; a++) { int c = 0, rc = 0; size_t at = R[a].rfind("C "); if (at != std::string::npos && sscanf(R[a].c_str() + at, "C %d %d", &c, &rc) == 2) cnt[a] = c;
                    if (cnt[a] > 0) held_ok.push_back(a); if (M[a].multi) comp.push_back(a); }
                if (held_ok.empty()) return;
                J.clear(); std::vector<int> span;
                for (uint64_t i = 0; i < TRIPLES; i++) {
                    Job j{4, 0, 0, 0, 0};
                    j.a = (int)held_ok[rnd() % held_ok.size()]; j.p = (int)(rnd() % (uint64_t)cnt[j.a]);
                    bool sp = (rnd() & 1u) && !comp.empty();     /* half the draws: the second or the third ends the operation and starts the next */
                    j.b = (int)(rnd() % n); j.c = (int)(rnd() % n);
                    if (sp) { if (rnd() & 1u) j.b = (int)comp[rnd() % comp.size()]; else j.c = (int)comp[rnd() % comp.size()]; }
                    j.f = (int)(rnd() % 4u);
                    if ((j.f & 1) && cnt[j.b] == 0) j.f &= ~1; if ((j.f & 2) && cnt[j.c] == 0) j.f &= ~2;
                    if (j.f & 1) j.r = (int)(rnd() % (uint64_t)cnt[j.b]);
                    if (j.f & 2) j.pc = (int)(rnd() % (uint64_t)cnt[j.c]);
                    int nh = 1 + (j.f & 1) + ((j.f >> 1) & 1), fact = nh == 3 ? 6 : nh == 2 ? 2 : 1;
                    j.f |= (int)(rnd() % (uint64_t)fact) << 2;
                    J.push_back(j); span.push_back(M[j.b].multi || M[j.c].multi);
                }
                run_jobs(M, J, R);
                uint64_t v = 0, ab = 0, fin = 0, ns = 0;
                for (size_t i = 0; i < J.size(); i++) {
                    const Job &j = J[i]; const std::string &s = R[i];
                    if (s == "X" || s.empty()) continue;
                    t3_drawn++; if (span[i]) { t3_span++; ns++; }
                    if (s.rfind("A ", 0) == 0) { ab++; aborts[s.substr(2)]++; continue; }
                    size_t bar = s.find(" | ");
                    if (bar != std::string::npos) { v++; printf("VIOLATION %s: held %s at %d; %s %s %d; %s %s %d; order %d: %s\n", label, M[j.a].name.c_str(), j.p, (j.f & 1) ? "held" : "whole", M[j.b].name.c_str(), j.r,
                        (j.f & 2) ? "held" : "whole", M[j.c].name.c_str(), j.pc, j.f >> 2, s.substr(bar + 3).c_str());
                        if (getenv("SEARCH_FIRST")) { printf("SEARCH_STOPPED at the first violation\n"); fflush(stdout); exit(4); } continue; }
                    int ra, rb, fn; char d[40];
                    if (sscanf(s.c_str(), "R %d %d %d %39s", &ra, &rb, &fn, d) == 4 && fn) fin++;
                }
                printf("TRIPLES %s calls=%zu drawn=%zu spanning=%llu violations=%llu unfinished=%llu aborts=%llu\n", label, n, J.size(), (unsigned long long)ns, (unsigned long long)v, (unsigned long long)fin, (unsigned long long)ab);
                fflush(stdout);
                t3_viol += v; t3_ab += ab; t3_fin += fin;
                return;
            }
            std::vector<Job> J; std::vector<std::string> R;
            for (size_t a = 0; a < n; a++) J.push_back({0, (int)a, 0, 0, 0});
            run_jobs(M, J, R);
            std::vector<int> cnt(n, 0);
            for (size_t a = 0; a < n; a++) { int c = 0, rc = 0; size_t at = R[a].rfind("C "); if (at != std::string::npos && sscanf(R[a].c_str() + at, "C %d %d", &c, &rc) == 2) cnt[a] = c;
                if (getenv("SEARCH_PTLOG")) printf("COUNT %s = %d\n%s\n", M[a].name.c_str(), c, R[a].c_str()); }
            /* serial outcomes */
            J.clear(); J.push_back({1, 0, 0, 0, 0});
            for (size_t a = 0; a < n; a++) J.push_back({1, (int)a, 0, 1, 0});
            for (size_t a = 0; a < n; a++) for (size_t b = 0; b < n; b++) { J.push_back({1, (int)a, (int)b, 3, 0}); J.push_back({1, (int)a, (int)b, 4, 0}); }
            run_jobs(M, J, R);
            auto dig = [](const std::string &s) { int ra, rb, fin; char d[40]; if (sscanf(s.c_str(), "S %d %d %d %39s", &ra, &rb, &fin, d) == 4 && fin == 0) return std::string(d); return std::string(); };
            std::string none = dig(R[0]); std::vector<std::string> alone(n);
            for (size_t a = 0; a < n; a++) alone[a] = dig(R[1 + a]);
            std::vector<std::set<std::string>> ok(n * n);
            for (size_t a = 0; a < n; a++) for (size_t b = 0; b < n; b++) {
                auto &s = ok[a * n + b]; s.insert(none); s.insert(alone[a]); s.insert(alone[b]);
                s.insert(dig(R[1 + n + 2 * (a * n + b)])); s.insert(dig(R[2 + n + 2 * (a * n + b)])); s.erase(std::string());
            }
            /* the held schedules */
            J.clear();
            uint64_t ns = 0, nd = 0;
            for (size_t a = 0; a < n; a++) for (size_t b = 0; b < n; b++) for (int p = 0; p < cnt[a]; p++) {
                J.push_back({2, (int)a, (int)b, p, 0}); ns++;
                if (dbl) for (int r = 0; r < cnt[b]; r++) { J.push_back({3, (int)a, (int)b, p, r}); nd++; }
            }
            if (getenv("SEARCH_JOB")) { int a, b, p, r; sscanf(getenv("SEARCH_JOB"), "%d,%d,%d,%d", &a, &b, &p, &r);
                for (size_t x = 0; x < n; x++) printf("ITEM %zu %s\n", x, M[x].name.c_str());
                Job jj{3, a, b, p, r}; printf("JOB %s\n", child_run(M, jj).c_str()); exit(0); }
            run_jobs(M, J, R);
            uint64_t v = 0, st = 0, ab = 0, i3 = 0;
            for (size_t i = 0; i < J.size(); i++) {
                const Job &j = J[i]; const std::string &s = R[i];
                if (getenv("SEARCH_TRACE") && std::string(getenv("SEARCH_TRACE")) == M[j.a].name + "|" + M[j.b].name)
                    printf("TRACE kind=%d p=%d r=%d cntA=%d cntB=%d -> %s\n", j.kind, j.p, j.r, cnt[j.a], cnt[j.b], s.c_str());
                std::string who = std::string(label) + ": held " + M[j.a].name + " at point " + std::to_string(j.p) + (j.kind == 3 ? ", held " + M[j.b].name + " at point " + std::to_string(j.r) : ", then " + M[j.b].name);
                if (s.rfind("A ", 0) == 0) { aborts[s.substr(2)]++; ab++; continue; }
                if (s == "X" || s.empty()) continue;
                size_t bar = s.find(" | ");
                if (bar != std::string::npos) { v++; std::string msg = s.substr(bar + 3); std::string key = std::string(label) + M[j.a].name + M[j.b].name + msg.substr(0, 40);
                    if (seen.insert(key).second) printf("VIOLATION %s: %s\n", who.c_str(), msg.c_str());
                    if (getenv("SEARCH_FIRST")) { printf("SEARCH_STOPPED at the first violation\n"); fflush(stdout); exit(4); }
                    continue; }
                int ra, rb, fin; char d[40];
                if (sscanf(s.c_str(), "R %d %d %d %39s", &ra, &rb, &fin, d) != 4) continue;
                if (fin) { bool serial_stalls = none.empty() || alone[j.a].empty() || alone[j.b].empty(); if (!serial_stalls) { st++; std::string key = std::string("stall") + label + M[j.a].name + M[j.b].name;
                    if (seen.insert(key).second) printf("STALL %s (finish %d)\n", who.c_str(), fin); } continue; }
                if (!M[j.a].multi && !M[j.b].multi && !ok[j.a * n + j.b].count(d)) { i3++; std::string key = std::string("i3") + label + M[j.a].name + M[j.b].name;
                    if (seen.insert(key).second) printf("VIOLATION %s: I3 the store matches no serial order\n", who.c_str());
                    if (getenv("SEARCH_FIRST")) { printf("SEARCH_STOPPED at the first violation\n"); fflush(stdout); exit(4); } }
            }
            printf("CHECKPOINT %s calls=%zu pairs=%zu points=%d single=%llu double=%llu violations=%llu i3=%llu stalls=%llu aborts=%llu\n", label, n, n * n,
                   [&] { int s2 = 0; for (int c : cnt) s2 += c; return s2; }(), (unsigned long long)ns, (unsigned long long)nd, (unsigned long long)v, (unsigned long long)i3, (unsigned long long)st, (unsigned long long)ab);
            fflush(stdout);
            tot_pairs += n * n; tot_single += ns; tot_double += nd; tot_viol += v; tot_i3 += i3; tot_stall += st; tot_abort += ab;
        };
        /* the honest path through every kind of state, a checkpoint at each */
        uint32_t next = 0;
        for (; next < 10; next++) if (update(next)) return 6;
        explore("idle");
        force(1);
        { uint32_t oq[4]; if (ecall_f_qdir(e0, oq)) return 6; }
        explore("full query, after the directory step");
        { FQStep s(FQ_VEC, 0u); if (!s.ok) return 6; }
        explore("full query, after the vector");
        for (uint32_t b = 0; b < S; b++) { FQStep s(FQ_ENT, b); if (!s.ok) return 6; }
        explore("full query, after the reads");
        for (uint32_t b = 0; b < S; b++) { FQStep s(FQ_R, b); if (!s.ok) return 6; }
        explore("full query, after the R scans");
        { FQStep s(FQ_FETCH, 0u); if (!s.ok) return 6; }
        explore("full query, after the fetch");                 /* the fetch before the merge */
        { FQStep s(FQ_MERGE, 0u); if (!s.ok) return 6; f_q_close(1u); }
        force(2);
        { uint32_t oq[4]; if (ecall_f_qdir(e0, oq)) return 6; }
        explore("two-tier query, after the directory step");
        { FQStep s(FQ_VEC, 0u); if (!s.ok) return 6; }
        for (uint32_t b = 0; b < S; b++) { FQStep s(FQ_TC, b); if (!s.ok) return 6; }
        explore("two-tier query, after the code blocks");
        for (uint32_t b = 0; b < S; b++) { FQStep s(FQ_R, b); if (!s.ok) return 6; }
        for (uint32_t b = 0; b < S; b++) { FQStep s(FQ_TF, b); if (!s.ok) return 6; }
        explore("two-tier query, after the second fetches");
        { FQStep s(FQ_FETCH, 0u); if (!s.ok) return 6; }
        { FQStep s(FQ_MERGE, 0u); if (!s.ok) return 6; f_q_close(1u); }
        force(0);
        if (ecall_f_u_dir(0, e0, 0, 200, &qdel)) return 6;
        explore("insert, after the directory step");
        for (uint32_t q2 = 0; q2 + 1 < S; q2++) if (ecall_f_u_oram(q2)) return 6;
        if (S > 1) explore("insert, one shard write left");
        if (ecall_f_u_oram(S - 1)) return 6;
        explore("insert, after the shard writes");
        if (ecall_f_u_pay()) return 6;
        explore("insert, after the payload write");
        if (ecall_f_u_r()) return 6;
        next++;
        { uint32_t qq; if (ecall_f_u_dir(1, e0, qdel, 201, &qq)) return 6; }
        explore("delete, after the directory step");
        for (uint32_t q2 = 0; q2 < S; q2++) if (ecall_f_u_oram(q2)) return 6;
        explore("delete, after the shard writes");
        if (ecall_f_del_tags()) return 6;
        explore("delete, after the tag pass");
        if (ecall_f_u_pay()) return 6;
        explore("delete, after the payload write");
        for (uint32_t t2 = 0; t2 + 1 < S; t2++) if (ecall_f_del_pass(t2, S)) return 6;
        explore("delete, one pass left");
        if (ecall_f_del_pass(S - 1, S)) return 6;
        explore("delete, after the passes");
        if (ecall_f_del_row()) return 6;
        next++;
        /* boundaries until one with a move */
        for (uint32_t k = 0;; k++) {
            if ((k + 1u) * N > nupd) { printf("SEARCH_INCOMPLETE no boundary with a move\n"); return 7; }
            for (; next < (k + 1u) * N; next++) if (update(next)) return 6;
            bool moves = false;
            if (k == 0 || true) {
                explore("boundary due");
                int nb = ecall_f_b_select(); if (nb < 0) return 6;
                moves = g_f.nmoves > 0;
                if (moves) explore("boundary, after selection");
                uint32_t mi = 0;
                for (int b = 0; b < nb; b++) {
                    int end = ecall_f_b_stage((uint32_t)b); if (end < 0) return 6;
                    if (moves && b == 0) explore("boundary, after the first stage");
                    for (; mi < (uint32_t)end; mi++) {
                        for (uint32_t q2 = 0; q2 < S; q2++) {
                            if (moves && mi == 0 && q2 == S - 1u && S > 1) explore("boundary, one move part left");
                            int rc; do rc = ecall_f_b_move(q2, mi); while (rc == F_MORE); if (rc) return 6; }
                        if (moves && mi == 0) explore("boundary, after the first move's parts");
                        if (ecall_f_b_mdone(mi)) return 6;
                        if (moves && mi == 0) explore("boundary, after the first mdone");
                    }
                }
                if (moves) explore("boundary, before compaction");
                if (ecall_f_b_compact()) return 6;
            }
            if (moves) break;
        }
        explore("after the boundary");
        if (TRIPLES) {
            double n3 = (double)t3_drawn, ns3 = (double)t3_span;
            printf("TRIPLE_DONE S=%u drawn=%llu spanning=%llu violations=%llu unfinished=%llu aborts=%llu bound95_all=%.3g bound95_spanning=%.3g\n", S, (unsigned long long)t3_drawn, (unsigned long long)t3_span,
                   (unsigned long long)t3_viol, (unsigned long long)t3_fin, (unsigned long long)t3_ab, n3 > 0 ? 1.0 - pow(0.05, 1.0 / n3) : 1.0, ns3 > 0 ? 1.0 - pow(0.05, 1.0 / ns3) : 1.0);
            for (auto &a : aborts) printf("ABORT %llu x %s\n", (unsigned long long)a.second, a.first.c_str());
            return t3_viol ? 4 : 0;
        }
        printf("SEARCH_DONE S=%u pairs=%llu single=%llu double=%llu violations=%llu i3=%llu stalls=%llu aborts=%llu\n", S, (unsigned long long)tot_pairs, (unsigned long long)tot_single,
               (unsigned long long)tot_double, (unsigned long long)tot_viol, (unsigned long long)tot_i3, (unsigned long long)tot_stall, (unsigned long long)tot_abort);
        for (auto &a : aborts) printf("ABORT %llu x %s\n", (unsigned long long)a.second, a.first.c_str());
        return tot_viol || tot_i3 ? 4 : 0;
    }
    if (argc > 3 && !strcmp(argv[3], "--phase")) {
        g_ev = NULL;
#define REFUSE(x) do { checks++; int rc_ = (x); if (rc_ != F_EPHASE) { printf("PHASE_UNREFUSED %s\n", #x); return 5; } } while (0)
#define REFUSEN(x) do { checks++; int rc_ = (x); if (rc_ != -(int)F_EPHASE) { printf("PHASE_UNREFUSED %s\n", #x); return 5; } } while (0)
#define NOQUERY() do { checks++; if (f_query_ok()) { printf("PHASE_UNREFUSED query at line %d\n", __LINE__); return 5; } } while (0)
        uint32_t checks = 0, out, e0 = upd[0], q;
        REFUSE(ecall_f_u_oram(0)); REFUSE(ecall_f_u_pay()); REFUSE(ecall_f_u_r()); REFUSE(ecall_f_del_tags()); REFUSE(ecall_f_del_pass(0, g_S)); REFUSE(ecall_f_del_row());
        REFUSEN(ecall_f_b_select()); REFUSEN(ecall_f_b_stage(0)); REFUSE(ecall_f_b_move(0, 0)); REFUSE(ecall_f_b_mdone(0)); REFUSE(ecall_f_b_compact());
#define MOVE1(q_, mi_) ({ int rc_; do rc_ = ecall_f_b_move(q_, mi_); while (rc_ == F_MORE); rc_; })
        /* an insert */
        if (ecall_f_u_dir(0, e0, 0, 1, &out)) return 6;
        REFUSE(ecall_f_u_dir(0, e0, 0, 1, &out)); NOQUERY(); REFUSE(ecall_f_u_pay()); REFUSE(ecall_f_u_r()); REFUSE(ecall_f_u_oram(g_S)); REFUSEN(ecall_f_b_select());
        if (ecall_f_u_oram(0)) return 6;
        REFUSE(ecall_f_u_oram(0));
        for (q = 1; q < g_S; q++) if (ecall_f_u_oram(q)) return 6;
        REFUSE(ecall_f_del_tags()); REFUSE(ecall_f_u_r());
        if (ecall_f_u_pay()) return 6;
        REFUSE(ecall_f_u_pay()); NOQUERY();
        if (ecall_f_u_r()) return 6;
        REFUSE(ecall_f_u_r());
        /* a delete of that record */
        if (ecall_f_u_dir(1, e0, out, 2, &q)) return 6;
        for (q = 0; q < g_S; q++) if (ecall_f_u_oram(q)) return 6;
        REFUSE(ecall_f_u_pay()); REFUSE(ecall_f_u_r()); REFUSE(ecall_f_del_pass(0, g_S)); REFUSE(ecall_f_del_row());
        if (ecall_f_del_tags()) return 6;
        REFUSE(ecall_f_del_tags()); REFUSE(ecall_f_del_pass(0, g_S)); NOQUERY();
        if (ecall_f_u_pay()) return 6;
        REFUSE(ecall_f_u_r()); REFUSE(ecall_f_del_row()); REFUSE(ecall_f_del_pass(0, g_S + 1u)); REFUSE(ecall_f_del_pass(g_S, g_S));
        if (ecall_f_del_pass(0, g_S)) return 6;
        REFUSE(ecall_f_del_pass(0, g_S));
        for (q = 1; q < g_S; q++) if (ecall_f_del_pass(q, g_S)) return 6;
        if (ecall_f_del_row()) return 6;
        /* up to the boundary, which must run before another update */
        for (uint32_t i = 2; i < N; i++) if (update(i)) { fprintf(stderr, "update refused at %u\n", i); return 6; }
        REFUSE(ecall_f_u_dir(0, e0, 0, 1, &out));
        if (!f_query_ok()) { printf("PHASE_WRONG a query between updates refused\n"); return 5; }
        int nb = ecall_f_b_select();
        if (nb <= 0) return 6;
        REFUSEN(ecall_f_b_select()); REFUSE(ecall_f_u_dir(0, e0, 0, 1, &out)); REFUSE(ecall_f_b_compact()); REFUSE(ecall_f_b_move(0, 0)); REFUSEN(ecall_f_b_stage((uint32_t)nb));
        /* between maintenance steps a query is admitted, and until it ends no step runs and no second query starts */
        { checks++; if (!f_query_ok()) { printf("PHASE_WRONG a query between steps refused\n"); return 5; }
          if (!f_q_enter()) return 6;
          REFUSE(f_q_enter() ? 0 : F_EPHASE); REFUSEN(ecall_f_b_stage(0));
          f_q_exit(); }
        if (nb > 1) REFUSEN(ecall_f_b_stage(1));
        uint32_t mi = 0;
        for (int b = 0; b < nb; b++) {
            int end = ecall_f_b_stage((uint32_t)b);
            if (end < 0) return 6;
            REFUSEN(ecall_f_b_stage((uint32_t)b));
            if (b + 1 < nb || (uint32_t)end > mi) REFUSE(ecall_f_b_compact());
            for (; mi < (uint32_t)end; mi++) {
                REFUSE(ecall_f_b_mdone(mi)); REFUSE(ecall_f_b_move(0, mi + 1u));
                if (!f_q_enter()) return 6;
                REFUSE(ecall_f_b_move(0, mi));
                f_q_exit();
                if (MOVE1(0, mi)) return 6;
                REFUSE(ecall_f_b_move(0, mi));
                for (q = 1; q < g_S; q++) if (MOVE1(q, mi)) return 6;
                if (!f_q_enter()) return 6;
                REFUSE(ecall_f_b_mdone(mi));
                f_q_exit();
                if (ecall_f_b_mdone(mi)) return 6;
                REFUSE(ecall_f_b_mdone(mi));
            }
        }
        if (!f_q_enter()) return 6;
        REFUSE(ecall_f_b_compact());
        f_q_exit();
        if (ecall_f_b_compact()) return 6;
        REFUSE(ecall_f_b_compact());
        if (!f_query_ok() || update(N)) { printf("PHASE_WRONG after the boundary\n"); return 5; }
        printf("PHASE_TEST PASS refused=%u\n", checks);
        return 0;
    }
    const bool ans_check = getenv("H3Y_CHECK") != nullptr;
    g_ansf = getenv("H3Y_ANS") ? fopen(getenv("H3Y_ANS"), "w") : nullptr;
    std::set<uint64_t> cyn_seen; uint64_t cyn_total = 0, flip_bad = 0, flip_checks = 0;
    for (uint32_t i = 0; i < nupd; i++) {
        if (i % N == 0 && g_ev) fprintf(g_ev, "U %u\n", k0 + i / N);
        CK(update(i) ? F_EPHASE : 0);
        if ((i + 1) % N == 0) {
            snap_take(nU);
            uint64_t apre = 0;
            if (ans_check) {                                 /* every answer before the boundary, and which entities to ask at its yields */
                std::vector<uint32_t> wr; apre = ans_all(g_apre, &wr);
                g_achk = wr; for (uint32_t e = 0; e < nU; e += 97u) g_achk.push_back(e);
                g_lanes_seen = 0;
            }
            int nb = ecall_f_b_select();
            CKN(nb);
            snap_point();
            uint32_t mi = 0;
            for (int b = 0; b < nb; b++) {
                int end = ecall_f_b_stage((uint32_t)b);
                CKN(end);
                snap_point();
                for (; mi < (uint32_t)end; mi++) { int more; do { more = 0; for (uint32_t q = 0; q < g_S; q++) { int mrc = ecall_f_b_move(q, mi); if (mrc == F_MORE) more = 1; else CK(mrc); } snap_point(); } while (more); CK(ecall_f_b_mdone(mi)); snap_point(); }
            }
            CK(ecall_f_b_compact());
            g_snap.clear();
            {   uint64_t cy = ecall_f_stat(21); cyn_seen.insert(cy); cyn_total += cy; }
            if (ans_check) {                                 /* after the flip, every answer against the one before the boundary */
                std::vector<Ans> post; uint64_t apost = ans_all(post);
                for (uint32_t e = 0; e < nU; e++) flip_bad += post[e] != g_apre[e];
                flip_checks += nU;
                if (g_ansf) fprintf(g_ansf, "B %u %016llx %016llx\n", g_f.k, (unsigned long long)apre, (unsigned long long)apost);
                g_apre.clear();
            }
            if (uint32_t pb = ecall_f_pay_check(1)) { fprintf(stderr, "PAY_CHECK bad=%u at %u\n", pb, i); return 3; }
            if (ecall_f_stat(2)) { fprintf(stderr, "STAGE_MISMATCH at %u\n", i); return 3; }
            if (g_f.region > (int64_t)C) { fprintf(stderr, "R above C\n"); return 3; }
            if (ecall_f_stat(11) != (uint64_t)g_f.region) { fprintf(stderr, "OCC %llu region %lld at boundary %u\n", (unsigned long long)ecall_f_stat(11), (long long)g_f.region, g_f.k); return 3; }
        }
    }
    uint64_t bad = 0, recsum = 0, tombbad = 0;
    for (uint32_t e = 0; e < nU; e++) {
        std::sort(tomb[e].begin(), tomb[e].end());
        tomb[e].erase(std::unique(tomb[e].begin(), tomb[e].end()), tomb[e].end());
        uint32_t s; bad += ecall_f_verify(e, &s, tomb[e].data(), (uint32_t)tomb[e].size()); recsum += s;
    }
    /* every delete left its tombstone where the record is */
    for (uint32_t e = 0; e < nU; e++) for (uint32_t q : tomb[e]) {
        FDirCtx x; memset(&x, 0, sizeof(x)); x.op = OP_READ; FDirE o = f_dir(e, x);
        if (q >= o.size) continue;
        if (q < o.p) { uint8_t r[921]; f_read_one(o.start + q, r); uint32_t m; memcpy(&m, r + 16, 4); tombbad += m != F_TOMBMARK; }
        else { uint64_t key = ((uint64_t)e << 32) | q; uint32_t ok = 0; for (uint32_t s = 0; s < g_f.F; s++) ok += g_tag[s].key == key && (g_tag[s].fl & FL_TOMB) && nb_lane(s) == 0xFFFFFFFFu; tombbad += ok != 1; }
    }
    printf("SNAPSHOT checks=%llu bad=%llu\n", (unsigned long long)g_snap_checks, (unsigned long long)g_snap_bad);
    {   std::string cs; for (uint64_t c : cyn_seen) cs += (cs.empty() ? "" : ",") + std::to_string(c);
        printf("H3Y yields_per_compaction=%s total=%llu", cs.c_str(), (unsigned long long)cyn_total);
        if (ans_check) printf(" yield_points=%llu lanes=%llu final_chunk=%llu queries=%llu bad=%llu final_queries=%llu refused=%llu flip_checks=%llu flip_bad=%llu",
            (unsigned long long)g_cy_pts, (unsigned long long)g_cy_lanes, (unsigned long long)g_cy_final, (unsigned long long)g_cy_checks, (unsigned long long)g_cy_bad,
            (unsigned long long)g_cy_finalchecks, (unsigned long long)g_cy_refused, (unsigned long long)flip_checks, (unsigned long long)flip_bad);
        printf("\n"); }
    if (g_ansf) fclose(g_ansf);
    printf("H3T codeops=%llu real=%llu\n", (unsigned long long)g_codeops, (unsigned long long)g_codereal);
    printf("NATIVE_DONE boundaries=%u updates=%u deletes=%llu bad=%llu tombbad=%llu records=%llu region=%lld cohorts=%u stale=%llu passes=%llu dirops=%llu wr=%llu rd=%llu bump=%u nrec_max=%u\n",
           g_f.boundaries, nupd, (unsigned long long)deletes, (unsigned long long)bad, (unsigned long long)tombbad, (unsigned long long)recsum, (long long)g_f.region, g_f.ncoh,
           (unsigned long long)g_f.stale_total, (unsigned long long)g_f.passes_total, (unsigned long long)g_blockops, (unsigned long long)g_wrops, (unsigned long long)g_rdops, g_f.bump, g_f.nrec_max);
    if (g_ev) fclose(g_ev);
    return bad || tombbad || g_snap_bad || g_cy_bad || flip_bad ? 4 : 0;
}
