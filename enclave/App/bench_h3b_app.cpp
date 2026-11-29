/* driver.
 *   app ENC stash D LOAD BATCHES NIDS                    stash occupancy at LOAD blocks per leaf (one shard, one map level)
 *   app ENC grid  S N D0 L WS RS REPS ROUNDS SEED RERANK [SCAN]
 *        timed entity reads over the W x R grid, RERANK per-id reads, and (SCAN > 0) the oblivious scan of SCAN records,
 *        all in one process and one balanced order, so every arm sees the same host
 *   app ENC h3c   S N D0 L RS REPS ROUNDS SEED          cells: entity reads with K R payloads, moves, directory
 *   app ENC tmove S N D0 L w w2 NQ OUT                    host traces of NQ moves each of two entities (H3B_TRACE build)
 *   app ENC h3d   S N D0 L R REPS ROUNDS SEED          cells: the base read against the p-and-dummies read, sorts
 *   app ENC tdum  S N D0 L W pA pB NQ OUT                 host traces of reads of two entities of width W, runs pA, pB
 *   app ENC trace S N D0 L W NQ OUT                       host traces of NQ reads each of two entities (H3B_TRACE build)
 * WS and RS are comma lists. Timed sections hold /timing.lock. CSV rows go to stdout, everything else to stderr. */
#include "bench_common_app.h"
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <string>
#include <algorithm>

#define NODE_CT 3744ull
#define FAN 230u
#define RBLK 928u
#define BPC 64u
#define RMARK 0x7ABCDEF0u

static void die(const char *w, sgx_status_t st, long rc) { fprintf(stderr, "ERROR %s sgx=0x%x rc=%ld\n", w, st, rc); exit(2); }
static uint32_t dpos(uint32_t n) { uint32_t d = 1; while ((1u << d) < n) d++; return d; }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s); }
static std::vector<uint32_t> list(const char *s) { std::vector<uint32_t> v; std::string t(s); size_t p = 0;
    while (p <= t.size()) { size_t e = t.find(',', p); if (e == std::string::npos) e = t.size(); v.push_back((uint32_t)strtoul(t.substr(p, e - p).c_str(), 0, 10)); p = e + 1; } return v; }
static uint64_t xs(uint64_t *p) { uint64_t x = *p; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *p = x; return x; }

struct Pool {
    int T; std::vector<std::thread> th; std::mutex m; std::condition_variable cv, done;
    std::function<void(int)> job; int gen = 0, fin = 0; bool stop = false;
    explicit Pool(int t) : T(t) {
        for (int i = 0; i < t; i++) th.emplace_back([this, i] { pin(i); int seen = 0; std::unique_lock<std::mutex> lk(m);
            for (;;) { cv.wait(lk, [&] { return stop || gen != seen; }); if (stop) return; seen = gen; lk.unlock();
                job(i); lk.lock(); if (++fin == T) done.notify_one(); } });
    }
    void run(std::function<void(int)> f) {
        std::unique_lock<std::mutex> lk(m); job = f; fin = 0; gen++; cv.notify_all(); done.wait(lk, [&] { return fin == T; });
    }
    ~Pool() { { std::lock_guard<std::mutex> lk(m); stop = true; cv.notify_all(); } for (auto &t : th) t.join(); }
};

struct Store { uint32_t S, n, D0, L; std::vector<uint32_t> nq; };

static std::function<void(uint32_t, uint32_t)> g_before_load;
/* Allocate and load every shard (load in parallel, one thread per shard). */
static Store setup(uint32_t S, uint32_t n, uint32_t D0, uint32_t L) {
    Store st{S, n, D0, L, {}};
    double t0 = now_s();
    for (uint32_t q = 0; q < S; q++) {
        uint32_t nq = (n - q + S - 1) / S; st.nq.push_back(nq);
        uint32_t nk = nq, D[3] = {D0, 0, 0}; uint64_t by[3] = {0, 0, 0}; uint8_t *tr[3] = {0, 0, 0};
        for (uint32_t k = 1; k <= L; k++) { nk = (nk + FAN - 1) / FAN; D[k] = dpos(nk); }
        for (uint32_t k = 0; k <= L; k++) { by[k] = ((2ull << D[k]) - 1) * NODE_CT; tr[k] = (uint8_t *)big_alloc(by[k]); }
        int rc = 0; sgx_status_t s = ecall_h3b_alloc(g_eid, &rc, q, S, nq, D0, L, tr[0], by[0], tr[1], by[1], tr[2], by[2]);
        if (s || rc) die("alloc", s, rc);
        if (q == 0) { fprintf(stderr, "GEOM S=%u n=%u shard_blocks=%u", S, n, nq); nk = nq;
            for (uint32_t k = 0; k <= L; k++) { if (k) nk = (nk + FAN - 1) / FAN; fprintf(stderr, " level%u: %u blocks D=%u host=%.2fGB;", k, nk, D[k], by[k] / 1e9); }
            fprintf(stderr, " top map %u entries in enclave\n", nk); }
    }
    if (g_before_load) g_before_load(S, n);
    std::vector<std::thread> ths;
    for (uint32_t q = 0; q < S; q++) ths.emplace_back([q] { pin(q); int rc = 0; sgx_status_t s = ecall_h3b_load(g_eid, &rc, q);
        if (s || rc < 0) die("load", s, rc); fprintf(stderr, "LOAD shard=%u stash_after_load=%d\n", q, rc); });
    for (auto &t : ths) t.join();
    fprintf(stderr, "SETUP %.1f s\n", now_s() - t0);
    return st;
}

static uint32_t stash_peak(const Store &st) {
    uint32_t pk = 0, v;
    for (uint32_t q = 0; q < st.S; q++) for (uint32_t k = 0; k <= st.L; k++) { ecall_h3b_stash(g_eid, &v, q, k); pk = std::max(pk, v); }
    return pk;
}
static void check_mism(const Store &st) {
    for (uint32_t q = 0; q < st.S; q++) { uint64_t m; ecall_h3b_mism(g_eid, &m, q); if (m) { fprintf(stderr, "PAYLOAD_MISMATCH shard=%u\n", q); exit(5); } }
}

/* One entity read: shards in parallel, then R workers in parallel, then the merge. Times in ms. */
struct Times { double oram, r, merge, total; };
static Times entity_query(Pool *pool, const Store &st, uint32_t sg, uint32_t W, int rslot, uint32_t ent, uint64_t seed,
                          uint32_t olen, uint32_t *ids, bool scan_only = false) {
    Times t{};
    double t0 = now_s();
    ecall_h3b_query_vec(g_eid, seed);
    auto shard = [&](int q) { int rc = 0; sgx_status_t s = ecall_h3b_entity(g_eid, &rc, q, sg, W); if (s || rc) die("entity", s, rc); };
    if (!scan_only) { if (pool) pool->run(shard); else shard(0); }
    double t1 = now_s();
    if (rslot >= 0) {
        auto rs = [&](int i) { int rc = 0; sgx_status_t s = ecall_r_scan(g_eid, &rc, rslot, i, st.S, ent, seed); if (s || rc) die("rscan", s, rc); };
        if (pool) pool->run(rs); else rs(0);
    }
    double t2 = now_s();
    int rc = 0; sgx_status_t s = ecall_h3b_merge(g_eid, &rc, st.S, rslot >= 0 ? st.S : 0, olen, ids); if (s || rc) die("merge", s, rc);
    double t3 = now_s();
    t.oram = (t1 - t0) * 1e3; t.r = (t2 - t1) * 1e3; t.merge = (t3 - t2) * 1e3; t.total = (t3 - t0) * 1e3;
    return t;
}

static int lock_timing() {
    int fd = open("/timing.lock", O_RDWR);
    if (fd < 0) { perror("timing.lock"); exit(4); }
    flock(fd, LOCK_EX);
    return fd;
}

#ifdef H3F
#include "h3f_app.inc"
#endif
int main(int argc, char **argv) {
    if (argc < 3) return 1;
    pin(0);
    create_enclave(argv[1]);
    std::string mode = argv[2];
#ifdef H3F
    if (mode == "h3f") { int rc = mode_h3f(argc, argv); sgx_destroy_enclave(g_eid); return rc; }
#endif
    if (mode == "stash") {
        uint32_t D = atoi(argv[3]); double load = atof(argv[4]); uint32_t batches = atoi(argv[5]), nids = atoi(argv[6]);
        uint32_t n = (uint32_t)(load * (1u << D));
        Store st = setup(1, n, D, 1);
        uint32_t pk = stash_peak(st), last = 0;
        bool hist = getenv("STASH_HIST") != nullptr;
        std::vector<uint32_t> h0(2 * 2 * 65, 0);
        auto rd = [&](std::vector<uint32_t> &h) { for (uint32_t k = 0; k <= st.L && k < 2; k++) for (uint32_t i = 0; i < 65; i++) {
            ecall_h3b_stash(g_eid, &h[(k * 2 + 0) * 65 + i], 0, 1000 + 200 * k + i);
            ecall_h3b_stash(g_eid, &h[(k * 2 + 1) * 65 + i], 0, 1000 + 200 * k + 100 + i); } };
        if (hist) rd(h0);
        uint32_t warm = getenv("STASH_WARM") ? atoi(getenv("STASH_WARM")) : 0;
        auto dump = [&](uint32_t at) { std::vector<uint32_t> h1(2 * 2 * 65, 0); rd(h1);
            for (uint32_t k = 0; k <= st.L && k < 2; k++) for (int w = 0; w < 2; w++) {
                printf("HIST at=%u tree=%u kind=%s", at, k, w ? "post" : "pre");
                for (uint32_t i = 0; i < 65; i++) printf(" %u", h1[(k * 2 + w) * 65 + i] - h0[(k * 2 + w) * 65 + i]);
                printf("\n"); }
            fflush(stdout); };
        double t0 = now_s();
        for (uint32_t b = 0; b < batches; b++) {
            int rc = 0; sgx_status_t s = ecall_h3b_perid(g_eid, &rc, 0, nids, 0x51ull * (b + 1)); if (s || rc) die("perid", s, rc);
            last = stash_peak(st); pk = std::max(pk, last);
            if (hist && b + 1 == warm) rd(h0);
            if ((b + 1) % (batches / 10 ? batches / 10 : 1) == 0) { fprintf(stderr, "STASH_PROGRESS batch=%u peak=%u now=%u %.0fs\n", b + 1, pk, last, now_s() - t0);
                if (hist) dump(b + 1); }
        }
        check_mism(st);
        printf("STASH D=%u load=%.2f blocks=%u accesses=%llu peak_between_batches=%u final=%u cap=64 payload_ok=1\n",
               D, load, n, (unsigned long long)batches * nids * 2ull, pk, last);
    } else if (mode == "grid") {
        uint32_t S = atoi(argv[3]), n = atoi(argv[4]), D0 = atoi(argv[5]), L = atoi(argv[6]);
        std::vector<uint32_t> Ws = list(argv[7]), Rs = list(argv[8]);
        uint32_t reps = atoi(argv[9]), rounds = atoi(argv[10]); uint64_t seed = strtoull(argv[11], 0, 10);
        uint32_t rerank = atoi(argv[12]), scan_n = argc > 13 ? atoi(argv[13]) : 0;
        Store st = setup(S, n, D0, L);
        if (scan_n) Rs.push_back(scan_n);          /* the whole-store scan is the last R context */
        /* R regions, one context per size; marked records carry entity RMARK */
        for (size_t i = 0; i < Rs.size(); i++) {
            uint64_t rn = Rs[i], nb = (rn + 31) / 32, ch = (nb + BPC - 1) / BPC;
            uint8_t *plain = (uint8_t *)big_alloc(ch * BPC * RBLK), *cip = (uint8_t *)big_alloc(ch * (BPC * RBLK + 64));
            uint64_t x = seed * 31 + i + 1;
            for (uint64_t b = 0; b < ch * BPC; b++) {
                uint8_t *blk = plain + b * RBLK;
                for (uint32_t k = 0; k < 800; k += 8) { uint64_t r = xs(&x); memcpy(blk + k, &r, 8); }
                for (uint32_t j = 0; j < 32; j++) { uint64_t id = b * 32 + j; uint32_t e = (uint32_t)(xs(&x) & 0x7fffffff);
                    
#ifdef EVAL_K
                    if (j == 5 && b < EVAL_K) e = RMARK; memcpy(blk + 800 + 4 * j, &e, 4); }
#else
                    if (id == 7 || id == 1000 || id == rn - 1) e = RMARK; memcpy(blk + 800 + 4 * j, &e, 4); }
#endif

            }
            int rc = 0; sgx_status_t s = ecall_r_init(g_eid, &rc, i, cip, ch * (BPC * RBLK + 64), rn, BPC); if (s || rc) die("rinit", s, rc);
            std::vector<std::thread> ths;
            for (uint32_t t = 0; t < S; t++) ths.emplace_back([&, t] { int r2 = 0; sgx_status_t s2 = ecall_r_encrypt(g_eid, &r2, i, t, S, plain); if (s2 || r2) die("renc", s2, r2); });
            for (auto &t : ths) t.join();
            munmap(plain, ch * BPC * RBLK);
        }
        Pool *pool = S > 1 ? new Pool(S) : nullptr;
        std::vector<uint32_t> ids(1024);
        uint64_t x = seed | 1;
        /* functional check before timing: every W, entity RMARK in R slot 0 */
        for (uint32_t W : Ws) {
            
#ifdef EVAL_K
            uint32_t sg = (uint32_t)(xs(&x) % (n - W + 1)), olen = W + EVAL_K;
#else
            uint32_t sg = (uint32_t)(xs(&x) % (n - W + 1)), olen = W + 3;
#endif

            entity_query(pool, st, sg, W, 0, RMARK, 99, olen, ids.data());
            uint32_t mine = 0, pl = 0;
            for (uint32_t r = 0; r < olen; r++) { if (ids[r] - sg < W) mine++;
#ifdef EVAL_K
                if (ids[r] != UINT32_MAX && (ids[r] & 0x80000000u) && (ids[r] & 31u) == 5u && ((ids[r] & 0x7fffffffu) / 32u) < EVAL_K) pl++; }
#else
                if (ids[r] == (0x80000000u | 7) || ids[r] == (0x80000000u | 1000) || ids[r] == (0x80000000u | (Rs[0] - 1))) pl++; }
#endif

            fprintf(stderr, "ANSWER W=%u sg=%u entity_records=%u/%u marked_R=%u/3\n", W, sg, mine, W, pl);
            
#ifdef EVAL_K
            if (mine != W || pl != EVAL_K) {
#else
            if (mine != W || pl != 3) {
#endif
 fprintf(stderr, "ANSWER_FAIL\n"); return 6; }
        }
        check_mism(st);
        struct Cell { uint32_t W; int rslot; uint32_t R; bool perid, scan, plain, direct; int upd; };
        std::vector<Cell> cells;
        size_t nr = Rs.size() - (scan_n ? 1 : 0);
        for (uint32_t W : Ws) for (size_t i = 0; i < nr; i++) cells.push_back({W, (int)i, Rs[i], false, false});
        if (rerank) cells.push_back({rerank, -1, 0, true, false});
        if (scan_n) cells.insert(cells.begin() + cells.size() / 2, Cell{0, (int)nr, scan_n, false, true, false, false});
        const uint64_t A6N = 4000000ull;
        { uint64_t by = A6N * (RBLK + 64); uint8_t *pl = (uint8_t *)big_alloc(A6N * RBLK), *ci = (uint8_t *)big_alloc(by);
          uint64_t y = seed * 77 + 5;
          for (uint64_t q = 0; q < A6N * RBLK / 8; q++) { uint64_t r = xs(&y); memcpy(pl + q * 8, &r, 8); }
          int rc = 0; sgx_status_t s = ecall_r_init(g_eid, &rc, 4, ci, by, A6N * 32, 1); if (s || rc) die("a6init", s, rc);
          std::vector<std::thread> ths;
          for (uint32_t t = 0; t < S; t++) ths.emplace_back([&, t] { int r2 = 0; sgx_status_t s2 = ecall_r_encrypt(g_eid, &r2, 4, t, S, pl); if (s2 || r2) die("a6enc", s2, r2); });
          for (auto &t : ths) t.join();
          munmap(pl, A6N * RBLK); }
        for (uint32_t W : Ws) cells.push_back(Cell{W, -1, 0, false, false, false, true});
        if (scan_n) cells.push_back(Cell{0, (int)nr, scan_n, false, false, true, false});
#ifdef EVAL_SECOND
        if (argc > 14 && strcmp(argv[14], "0")) for (uint32_t W : list(argv[14])) cells.push_back(Cell{W, 0, Rs[0], false, false, false, false, 3});
        if (argc > 15 && strcmp(argv[15], "0")) { char *dup = strdup(argv[15]);
            for (char *p = strtok(dup, ","); p; p = strtok(NULL, ",")) { uint32_t nn = atoi(p), rr = atoi(strchr(p, 58) + 1); cells.push_back(Cell{nn, 0, rr, false, false, false, false, 4}); } }
#endif
#ifdef EVAL_UPDATE
        const uint32_t UN = 8000; uint64_t ucap = (uint64_t)Rs[0] * (928 + 16);
        uint8_t *urecs = (uint8_t *)big_alloc(ucap), *urows = (uint8_t *)big_alloc(UN * 48ull); uint64_t upos = 64;
        { uint32_t bad = 0; sgx_status_t s = ecall_u_check(g_eid, &bad, S, 0, urecs, urows, UN); if (s) die("ucheck", s, 0);
          fprintf(stderr, "UPDATE_CHECK bad=%u\n", bad); printf("# UPDATE_CHECK bad=%u\n", bad); if (bad) exit(3); }
        cells.push_back(Cell{1, 0, Rs[0], false, false, false, false, 1}); cells.push_back(Cell{0, 0, Rs[0], false, false, false, false, 2});
#endif
        int fd = lock_timing();
        printf("round,dir,W,R,mode,rep,ms_total,ms_oram,ms_r,ms_merge,stash_peak\n");
        for (uint32_t rd = 0; rd < rounds; rd++) {
            std::vector<Cell> order = cells;
            if (rd % 2) std::reverse(order.begin(), order.end());
            for (const Cell &c : order) {
                for (uint32_t rep = 0; rep < reps + 3; rep++) {
                    Times t;
                    uint64_t qs = xs(&x);
#ifdef EVAL_SECOND
                    if (c.upd == 3) {
                        if (rep >= 11) continue;
                        uint32_t perq = std::min(216u, 1000u / S), per = perq * S, sg = (uint32_t)(qs % (n - c.W + 1));
                        double t0 = now_s(); ecall_h3b_query_vec(g_eid, qs);
                        double tm = 0;
                        for (uint32_t off = 0; off < c.W; off += per) { uint32_t w = std::min(per, c.W - off);
                            auto sh = [&](int q) { int rc = 0; sgx_status_t s = ecall_h3b_entity(g_eid, &rc, q, sg + off, w); if (s || rc) die("pad", s, rc); };
                            if (pool) pool->run(sh); else sh(0);
                            double a = now_s(); int rc = 0; sgx_status_t s = ecall_h3b_merge(g_eid, &rc, S, 0, 10, ids.data()); if (s || rc) die("padm", s, rc); tm += now_s() - a; }
                        double t1 = now_s();
                        auto rs = [&](int i) { int rc = 0; sgx_status_t s = ecall_r_scan(g_eid, &rc, 0, i, S, (uint32_t)qs, qs); if (s || rc) die("padr", s, rc); };
                        if (pool) pool->run(rs); else rs(0);
                        double t2 = now_s(); { int rc = 0; sgx_status_t s = ecall_h3b_merge(g_eid, &rc, S, S, 10, ids.data()); if (s || rc) die("padm2", s, rc); }
                        double t3 = now_s();
                        t = Times{(t1 - t0 - tm) * 1e3, (t2 - t1) * 1e3, (t3 - t2 + tm) * 1e3, (t3 - t0) * 1e3};
                    } else if (c.upd == 4) {
                        uint32_t bl = (c.W + 35) / 36, rq = (c.R + S - 1) / S, sg = (uint32_t)(qs % (n - bl + 1));
                        double t0 = now_s(); ecall_h3b_query_vec(g_eid, qs);
                        auto f1 = [&](int q) { int rc = 0; sgx_status_t s = ecall_a0c_first(g_eid, &rc, q, sg, bl, rq, qs + q); if (s || rc) die("a0c", s, rc); };
                        if (pool) pool->run(f1); else f1(0);
                        auto f2 = [&](int q) { int rc = 0; sgx_status_t s = ecall_h3b_perid(g_eid, &rc, q, rq, qs + q); if (s || rc) die("a0cf", s, rc); };
                        if (pool) pool->run(f2); else f2(0);
                        double t1 = now_s();
                        auto rs = [&](int i) { int rc = 0; sgx_status_t s = ecall_r_scan(g_eid, &rc, 0, i, S, (uint32_t)qs, qs); if (s || rc) die("a0cr", s, rc); };
                        if (pool) pool->run(rs); else rs(0);
                        double t2 = now_s(); { int rc = 0; sgx_status_t s = ecall_h3b_merge(g_eid, &rc, S, S, 10, ids.data()); if (s || rc) die("a0cm", s, rc); }
                        double t3 = now_s();
                        t = Times{(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3};
                    } else
#endif
#ifdef EVAL_UPDATE
                    if (c.upd) {
                        uint32_t sg = (uint32_t)(qs % (n - 2000 * S)), ir = c.upd == 1, ent = (uint32_t)(qs >> 33);
                        double t0 = now_s();
                        { uint64_t ov = 0; sgx_status_t s = ecall_h3c_dir(g_eid, &ov, ent, qs); if (s || ov == UINT64_MAX) die("dir", s, 0); }
                        double t1 = now_s();
                        auto f = [&](int q) { int rc = 0; sgx_status_t s = ecall_u_oram(g_eid, &rc, q, sg, ir, qs); if (s || rc) die("uoram", s, rc); };
                        if (pool) pool->run(f); else f(0);
                        double t2 = now_s();
                        { int rc = 0; sgx_status_t s = ecall_u_r(g_eid, &rc, 0, upos++, ent, ir, qs, urecs, urows, UN); if (s || rc) die("ur", s, rc); }
                        double t3 = now_s();
                        t = Times{(t2 - t1) * 1e3, (t3 - t2) * 1e3, (t1 - t0) * 1e3, (t3 - t0) * 1e3};
                    } else
#endif
                    if (c.direct) {
                        ecall_h3b_query_vec(g_eid, qs);
                        uint32_t sg = (uint32_t)(qs % (A6N - c.W));
                        double t0 = now_s();
                        int rc = 0; sgx_status_t s = ecall_a6_read(g_eid, &rc, 4, sg, c.W); if (s || rc) die("a6", s, rc);
                        t = Times{(now_s() - t0) * 1e3, 0, 0, (now_s() - t0) * 1e3};
                    } else if (c.plain) {
                        double t0 = now_s();
                        auto f = [&](int i) { int rc = 0; sgx_status_t s = ecall_a1v_plain(g_eid, &rc, c.rslot, i, S, qs); if (s || rc) die("plain", s, rc); };
                        if (pool) pool->run(f); else f(0);
                        t = Times{(now_s() - t0) * 1e3, 0, 0, (now_s() - t0) * 1e3};
                    } else if (c.perid) {
                        double t0 = now_s();
                        auto f = [&](int q) { int rc = 0; sgx_status_t s = ecall_h3b_perid(g_eid, &rc, q, c.W, qs + q); if (s || rc) die("perid", s, rc); };
                        if (pool) pool->run(f); else f(0);
                        t = Times{(now_s() - t0) * 1e3, 0, 0, (now_s() - t0) * 1e3};
                    } else if (c.scan) {
                        t = entity_query(pool, st, 0, 0, c.rslot, (uint32_t)qs, qs, 100, ids.data(), true);
                    } else {
                        uint32_t sg = (uint32_t)(qs % (n - c.W + 1));
                        
#ifdef EVAL_K
                        t = entity_query(pool, st, sg, c.W, c.rslot, sg, qs, EVAL_K, ids.data());
#else
                        t = entity_query(pool, st, sg, c.W, c.rslot, sg, qs, c.W, ids.data());
#endif

                    }
                    if (rep < 3) continue;
                    printf("%u,%c,%u,%u,%s,%u,%.4f,%.4f,%.4f,%.4f,%u\n", rd, rd % 2 ? 'D' : 'A', c.W, c.R, c.upd == 3 ? "pad" : c.upd == 4 ? "a0c" : c.upd == 1 ? "update_run" : c.upd == 2 ? "update_R" : c.direct ? "direct" : c.plain ? "plain" : c.perid ? "perid" : c.scan ? "scan" : "entity",
                           rep - 3, t.total, t.oram, t.r, t.merge, (rep == reps + 2) ? stash_peak(st) : 0u);
                }
                fflush(stdout);
            }
        }
        flock(fd, LOCK_UN); close(fd);
        check_mism(st);
        fprintf(stderr, "GRID_DONE payload_ok=1\n");
        delete pool;
    } else if (mode == "h3c" || mode == "tmove") {
        uint32_t S = atoi(argv[3]), n = atoi(argv[4]), D0 = atoi(argv[5]), L = atoi(argv[6]);
        Store st = setup(S, n, D0, L);
        Pool *pool = S > 1 ? new Pool(S) : nullptr;
        const uint32_t DIRB = 1000;
        uint32_t lim = n - S * (DIRB + 400) - 400;         /* runs stay clear of the directory and the shard ends */
        uint64_t x = 0x9E37ull;
        auto move = [&](uint32_t so, uint32_t w, uint32_t sn, uint32_t w2, uint32_t ent) {
            uint64_t v = ((uint64_t)w2 << 32) | sn, old;
            ecall_h3c_dir(g_eid, &old, ent, v);
            auto f = [&](int q) { int rc = 0; sgx_status_t s = ecall_h3c_move(g_eid, &rc, q, so, w, sn, w2); if (s || rc) die("move", s, rc); };
            if (pool) pool->run(f); else f(0);
        };
        auto pick = [&](uint32_t w2, uint32_t &so, uint32_t &sn) {   /* sn = so mod S, runs disjoint */
            for (;;) {
                so = (uint32_t)(xs(&x) % lim); sn = (uint32_t)(xs(&x) % lim);
                sn -= (sn % S + S - so % S) % S;
                if (sn + w2 + S < so || so + w2 + S < sn) return;
            }
        };
        if (mode == "tmove") {
            uint32_t w = atoi(argv[7]), w2 = atoi(argv[8]), nq = atoi(argv[9]);
            FILE *f = fopen(argv[10], "wb");
            std::vector<uint64_t> buf(1u << 22);
            uint32_t soA = n / 3 + 17, soB = (uint32_t)(2ull * n / 3) + 101, z, cnt;
            ecall_h3b_trace(g_eid, &z, 0, nullptr, 0);
            for (uint32_t i = 0; i < 2 * nq; i++) {
                uint32_t so = (i % 2) ? soB : soA, sn = so + S * (w2 + 2) * (i / 2 + 1);
                ecall_h3b_trace(g_eid, &z, 1, nullptr, 0);
                move(so, w, sn, w2, (i % 2) ? 777777u : 123456u);
                ecall_h3b_trace(g_eid, &cnt, 0, buf.data(), (uint32_t)buf.size());
                uint32_t hdr[4] = {i, i % 2, so, cnt};
                fwrite(hdr, 4, 4, f); fwrite(buf.data(), 8, cnt, f);
            }
            fclose(f);
            check_mism(st);
            fprintf(stderr, "TMOVE_DONE w=%u w2=%u nq=%u A=%u B=%u\n", w, w2, nq, soA, soB);
            delete pool;
            sgx_destroy_enclave(g_eid);
            return 0;
        }
        std::vector<uint32_t> Rs = list(argv[7]);
        uint32_t reps = atoi(argv[8]), rounds = atoi(argv[9]); x = strtoull(argv[10], 0, 10) | 1;
        for (size_t i = 0; i < Rs.size(); i++) {               /* R codes (as the base read) and R payload ORAMs */
            uint64_t rn = Rs[i], nb = (rn + 31) / 32, ch = (nb + BPC - 1) / BPC;
            uint8_t *plain = (uint8_t *)big_alloc(ch * BPC * RBLK), *cip = (uint8_t *)big_alloc(ch * (BPC * RBLK + 64));
            uint64_t y = 77 * i + 5;
            for (uint64_t b = 0; b < ch * BPC; b++) {
                uint8_t *blk = plain + b * RBLK;
                for (uint32_t k = 0; k < 800; k += 8) { uint64_t r = xs(&y); memcpy(blk + k, &r, 8); }
                for (uint32_t j = 0; j < 32; j++) { uint64_t id = b * 32 + j; uint32_t e = (uint32_t)(xs(&y) & 0x7fffffff);
                    if (id % 997 == 3) e = RMARK; memcpy(blk + 800 + 4 * j, &e, 4); }
            }
            int rc = 0; sgx_status_t s = ecall_r_init(g_eid, &rc, i, cip, ch * (BPC * RBLK + 64), rn, BPC); if (s || rc) die("rinit", s, rc);
            std::vector<std::thread> ths;
            for (uint32_t t2 = 0; t2 < S; t2++) ths.emplace_back([&, t2] { int r2 = 0; sgx_status_t s2 = ecall_r_encrypt(g_eid, &r2, i, t2, S, plain); if (s2 || r2) die("renc", s2, r2); });
            for (auto &th : ths) th.join();
            munmap(plain, ch * BPC * RBLK);
            uint32_t D = dpos(rn); uint64_t by = ((2ull << D) - 1) * NODE_CT;
            double t0 = now_s();
            s = ecall_h3c_rpay_alloc(g_eid, &rc, i, rn, (uint8_t *)big_alloc(by), by); if (s || rc < 0) die("rpay", s, rc);
            fprintf(stderr, "RPAY F=%llu D=%u host=%.2fGB load %.1f s stash %d\n", (unsigned long long)rn, D, by / 1e9, now_s() - t0, rc);
        }
        /* functional checks: moves verified record by record; directory returns what was written; payload reads match */
        for (uint32_t w : {4u, 16u, 64u}) for (int rep = 0; rep < 3; rep++) {
            uint32_t so, sn; pick(2 * w, so, sn);
            move(so, w, sn, 2 * w, 4242);
            uint32_t bad = 0, b1;
            for (uint32_t q = 0; q < S; q++) { ecall_h3c_verify(g_eid, &b1, q, so, w, sn, 2 * w); bad += b1; }
            if (bad) { fprintf(stderr, "MOVE_FAIL w=%u so=%u sn=%u bad=%u\n", w, so, sn, bad); return 6; }
        }
        { uint64_t a, b; ecall_h3c_dir(g_eid, &a, 99, 0x1111); ecall_h3c_dir(g_eid, &a, 99, 0x2222); ecall_h3c_dir(g_eid, &b, 99, 0x2222);
          if (a != 0x1111 || b != 0x2222) { fprintf(stderr, "DIR_FAIL\n"); return 6; } }
        std::vector<uint32_t> ids(1024);
        for (size_t i = 0; i < Rs.size(); i++) {
            entity_query(pool, st, 5000, 10, (int)i, RMARK, 7, 10, ids.data());
            int rc = 0; sgx_status_t s = ecall_h3c_rfetch(g_eid, &rc, i, i, S, 32); if (s || rc) die("rfetch", s, rc);
        }
        uint64_t rm; ecall_h3c_rp_mism(g_eid, &rm); if (rm) { fprintf(stderr, "RPAY_MISMATCH\n"); return 6; }
        check_mism(st);
        fprintf(stderr, "H3C_CHECKS moves=9 verified, directory ok, payload reads ok\n");
        struct Cell { char kind; uint32_t W, ri, K, w, w2; };
        std::vector<Cell> cells;
        for (size_t i = 0; i < Rs.size(); i++) { cells.push_back({'E', 10, (uint32_t)i, 0, 0, 0}); cells.push_back({'E', 10, (uint32_t)i, 10, 0, 0}); }
        size_t mid = Rs.size() > 1 ? 1 : 0;
        cells.push_back({'E', 4, (uint32_t)mid, 10, 0, 0});
        cells.push_back({'E', 10, (uint32_t)mid, 32, 0, 0});
        for (uint32_t w : {4u, 16u, 64u}) cells.push_back({'M', 0, 0, 0, w, 2 * w});
        cells.push_back({'D', 0, 0, 0, 0, 0});
        int fd = lock_timing();
        printf("round,dir,kind,W,R,K,w,w2,rep,ms_total,ms_a,ms_b,ms_c\n");
        for (uint32_t rd = 0; rd < rounds; rd++) {
            std::vector<Cell> order = cells;
            if (rd % 2) std::reverse(order.begin(), order.end());
            for (const Cell &c : order) {
                for (uint32_t rep = 0; rep < reps + 3; rep++) {
                    double ta = 0, tb = 0, tc = 0, t0 = now_s();
                    if (c.kind == 'E') {
                        uint32_t sg = (uint32_t)(xs(&x) % lim);
                        Times t = entity_query(pool, st, sg, c.W, (int)c.ri, sg, x, c.W, ids.data());
                        double t1 = now_s();
                        if (c.K) { int rc = 0; sgx_status_t s = ecall_h3c_rfetch(g_eid, &rc, c.ri, c.ri, S, c.K); if (s || rc) die("rfetch", s, rc); }
                        ta = t.oram; tb = t.r + t.merge; tc = (now_s() - t1) * 1e3;
                    } else if (c.kind == 'M') {
                        uint32_t so, sn; pick(c.w2, so, sn);
                        uint64_t old; double t1 = now_s();
                        ecall_h3c_dir(g_eid, &old, (uint32_t)xs(&x), ((uint64_t)c.w2 << 32) | sn);
                        double t2 = now_s();
                        auto f = [&](int q) { int rc = 0; sgx_status_t s = ecall_h3c_move(g_eid, &rc, q, so, c.w, sn, c.w2); if (s || rc) die("move", s, rc); };
                        if (pool) pool->run(f); else f(0);
                        ta = (t2 - t1) * 1e3; tb = (now_s() - t2) * 1e3;
                    } else {
                        uint64_t old; ecall_h3c_dir(g_eid, &old, (uint32_t)xs(&x), xs(&x));
                    }
                    double tot = (now_s() - t0) * 1e3;
                    if (rep < 3) continue;
                    printf("%u,%c,%c,%u,%u,%u,%u,%u,%u,%.4f,%.4f,%.4f,%.4f\n", rd, rd % 2 ? 'D' : 'A', c.kind, c.W,
                           c.kind == 'E' ? Rs[c.ri] : 0, c.K, c.w, c.w2, rep - 3, tot, ta, tb, tc);
                }
                fflush(stdout);
            }
        }
        flock(fd, LOCK_UN); close(fd);
        check_mism(st);
        ecall_h3c_rp_mism(g_eid, &rm); if (rm) { fprintf(stderr, "RPAY_MISMATCH\n"); return 6; }
        fprintf(stderr, "H3C_DONE payload_ok=1 stash_peak=%u\n", stash_peak(st));
        delete pool;
    } else if (mode == "h3d" || mode == "tdum") {
        uint32_t S = atoi(argv[3]), n = atoi(argv[4]), D0 = atoi(argv[5]), L = atoi(argv[6]);
        Store st = setup(S, n, D0, L);
        Pool *pool = S > 1 ? new Pool(S) : nullptr;
        uint32_t lim = n - S * 400 - 400;
        std::vector<uint32_t> ids(1024);
        /* one read: kind 'B' (p = W) or kind 'D', then the R scan of slot rs (or none), then the merge */
        auto read = [&](char kind, uint32_t sg, uint32_t p, uint32_t W, int rs, uint64_t seed, uint32_t olen) {
            double t0 = now_s();
            ecall_h3b_query_vec(g_eid, seed);
            auto f = [&](int q) { int rc = 0; sgx_status_t s = kind == 'B' ? ecall_h3b_entity(g_eid, &rc, q, sg, W)
                                                                             : ecall_h3d_entity(g_eid, &rc, q, sg, p, W);
                                  if (s || rc) die("read", s, rc); };
            if (pool) pool->run(f); else f(0);
            double t1 = now_s();
            if (rs >= 0) { auto g = [&](int i) { int rc = 0; sgx_status_t s = ecall_r_scan(g_eid, &rc, rs, i, S, sg, seed); if (s || rc) die("rscan", s, rc); };
                           if (pool) pool->run(g); else g(0); }
            int rc = 0; sgx_status_t s = ecall_h3b_merge(g_eid, &rc, S, rs >= 0 ? S : 0, olen, ids.data()); if (s || rc) die("merge", s, rc);
            double t2 = now_s();
            return std::make_pair((t1 - t0) * 1e3, (t2 - t0) * 1e3);
        };
        if (mode == "tdum") {
            uint32_t W = atoi(argv[7]), pA = atoi(argv[8]), pB = atoi(argv[9]), nq = atoi(argv[10]);
            FILE *f = fopen(argv[11], "wb");
            std::vector<uint64_t> buf(1u << 22);
            uint32_t sgA = n / 3 + 17, sgB = (uint32_t)(2ull * n / 3) + 101, z, cnt;
            ecall_h3b_trace(g_eid, &z, 0, nullptr, 0);
            for (uint32_t i = 0; i < 2 * nq; i++) {
                uint32_t sg = (i % 2) ? sgB : sgA, pp = (i % 2) ? pB : pA;
                ecall_h3b_trace(g_eid, &z, 1, nullptr, 0);
                read('D', sg, pp, W, -1, 1000 + i, W);
                ecall_h3b_trace(g_eid, &cnt, 0, buf.data(), (uint32_t)buf.size());
                uint32_t hdr[4] = {i, i % 2, sg, cnt};
                fwrite(hdr, 4, 4, f); fwrite(buf.data(), 8, cnt, f);
            }
            fclose(f);
            check_mism(st);
            fprintf(stderr, "TDUM_DONE W=%u pA=%u pB=%u nq=%u A=%u B=%u\n", W, pA, pB, nq, sgA, sgB);
            delete pool; sgx_destroy_enclave(g_eid); return 0;
        }
        uint32_t R = atoi(argv[7]), reps = atoi(argv[8]), rounds = atoi(argv[9]); uint64_t x = strtoull(argv[10], 0, 10) | 1;
        {   uint64_t nb = (R + 31) / 32, ch = (nb + BPC - 1) / BPC;
            uint8_t *plain = (uint8_t *)big_alloc(ch * BPC * RBLK), *cip = (uint8_t *)big_alloc(ch * (BPC * RBLK + 64));
            uint64_t y = 99;
            for (uint64_t b = 0; b < ch * BPC; b++) { uint8_t *blk = plain + b * RBLK;
                for (uint32_t k = 0; k < 800; k += 8) { uint64_t r = xs(&y); memcpy(blk + k, &r, 8); }
                for (uint32_t j = 0; j < 32; j++) { uint32_t e = (uint32_t)(xs(&y) & 0x7fffffff); memcpy(blk + 800 + 4 * j, &e, 4); } }
            int rc = 0; sgx_status_t s = ecall_r_init(g_eid, &rc, 0, cip, ch * (BPC * RBLK + 64), R, BPC); if (s || rc) die("rinit", s, rc);
            std::vector<std::thread> ths;
            for (uint32_t t2 = 0; t2 < S; t2++) ths.emplace_back([&, t2] { int r2 = 0; sgx_status_t s2 = ecall_r_encrypt(g_eid, &r2, 0, t2, S, plain); if (s2 || r2) die("renc", s2, r2); });
            for (auto &th : ths) th.join();
        }
        /* functional check: the top p answers are exactly the run's p records, for p = W, 4, 1 */
        for (uint32_t W : {10u, 4u}) for (uint32_t p : {W, 4u, 1u}) {
            if (p > W) continue;
            for (int k = 0; k < 5; k++) {
                uint32_t sg = (uint32_t)(xs(&x) % lim);
                read('D', sg, p, W, -1, 5, W);
                uint32_t mine = 0; for (uint32_t r = 0; r < p; r++) mine += ids[r] - sg < p;
                if (mine != p) { fprintf(stderr, "H3D_ANSWER_FAIL W=%u p=%u got %u\n", W, p, mine); return 6; }
            }
        }
        check_mism(st);
        for (uint32_t lg : {14u, 17u, 20u}) { uint64_t c; ecall_h3d_sort(g_eid, &c, lg, 3); if (c == UINT64_MAX) { fprintf(stderr, "SORT_FAIL\n"); return 6; } }
        fprintf(stderr, "H3D_CHECKS answers ok for W in {10, 4}, p in {W, 4, 1}; sorts ordered\n");
        struct Cell { char kind; uint32_t W, p, lg; };
        std::vector<Cell> cells = {{'B', 10, 10, 0}, {'D', 10, 10, 0}, {'D', 10, 4, 0}, {'D', 10, 1, 0},
                                   {'B', 4, 4, 0}, {'D', 4, 4, 0}, {'D', 4, 1, 0},
                                   {'S', 0, 0, 14}, {'S', 0, 0, 17}, {'S', 0, 0, 20}};
        int fd = lock_timing();
        printf("round,dir,kind,W,p,logn,rep,ms_total,ms_oram\n");
        for (uint32_t rd = 0; rd < rounds; rd++) {
            std::vector<Cell> order = cells;
            if (rd % 2) std::reverse(order.begin(), order.end());
            for (const Cell &c : order) {
                uint32_t nrep = c.kind == 'S' ? (c.lg >= 20 ? 3 : 10) : reps;
                for (uint32_t rep = 0; rep < nrep + 3; rep++) {
                    double tot, oram = 0;
                    if (c.kind == 'S') { double t0 = now_s(); uint64_t cs; ecall_h3d_sort(g_eid, &cs, c.lg, rep + 1); tot = (now_s() - t0) * 1e3; }
                    else { auto r = read(c.kind, (uint32_t)(xs(&x) % lim), c.p, c.W, 0, x, c.W); oram = r.first; tot = r.second; }
                    if (rep < 3) continue;
                    printf("%u,%c,%c,%u,%u,%u,%u,%.4f,%.4f\n", rd, rd % 2 ? 'D' : 'A', c.kind, c.W, c.p, c.lg, rep - 3, tot, oram);
                }
                fflush(stdout);
            }
        }
        flock(fd, LOCK_UN); close(fd);
        check_mism(st);
        fprintf(stderr, "H3D_DONE payload_ok=1 stash_peak=%u\n", stash_peak(st));
        delete pool;
    } else if (mode == "trace") {
        uint32_t S = atoi(argv[3]), n = atoi(argv[4]), D0 = atoi(argv[5]), L = atoi(argv[6]), W = atoi(argv[7]), nq = atoi(argv[8]);
        const char *out = argv[9];
        Store st = setup(S, n, D0, L);
        Pool *pool = S > 1 ? new Pool(S) : nullptr;
        /* two entities in different map blocks, with different offsets inside a block and modulo the shard count */
        uint32_t sgA = n / 3 + 17, sgB = (uint32_t)(2ull * n / 3) + 101;
        FILE *f = fopen(out, "wb");
        std::vector<uint64_t> buf(1u << 22);
        std::vector<uint32_t> ids(1024);
        uint32_t z;
        ecall_h3b_trace(g_eid, &z, 0, nullptr, 0);
        for (uint32_t i = 0; i < 2 * nq; i++) {
            uint32_t sg = (i % 2) ? sgB : sgA;
            ecall_h3b_trace(g_eid, &z, 1, nullptr, 0);
            entity_query(pool, st, sg, W, -1, sg, 1000 + i, W, ids.data());
            uint32_t cnt;
            ecall_h3b_trace(g_eid, &cnt, 0, buf.data(), (uint32_t)buf.size());
            uint32_t hdr[4] = {i, i % 2, sg, cnt};
            fwrite(hdr, 4, 4, f); fwrite(buf.data(), 8, cnt, f);
        }
        fclose(f);
        check_mism(st);
        fprintf(stderr, "TRACE_DONE W=%u nq=%u A=%u B=%u\n", W, nq, sgA, sgB);
        delete pool;
    }
    sgx_destroy_enclave(g_eid);
    return 0;
}
