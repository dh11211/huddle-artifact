/* Setup-only structural admission. No authentication or history certification (package B).
 * All scalar/table policy is copied once. Images remain trusted, mutable host input.
 * AControl is deliberately independent of runtime FClaim and never held by shard loads. */
#ifndef F_A_MIN_ALPHA
#ifdef F_TEST
#define F_A_MIN_ALPHA 1u
#else
#define F_A_MIN_ALPHA 100u
#endif
#endif
static_assert(F_A_MIN_ALPHA >= 1u && F_A_MIN_ALPHA <= 256u, "setup alpha policy floor");
static_assert(T_RMAX <= F_RUNMAX, "every configured prefix must fit the read buffer");
/* the widest run read any public width can make on one shard, MAXC in bench_h3b.cpp. The native stand-in reads no
 * run and leaves F_RUNMAX open, so the bound is named here. */
#ifndef F_A_RUNREAD
#define F_A_RUNREAD 216u
#endif
#ifndef F_NATIVE
static_assert(F_RUNMAX <= F_A_RUNREAD, "the run margin covers every full read");
#endif
struct AExtent { uintptr_t lo, hi; };
static struct AState {
    APlan p; uint32_t guard, admitted, alloc[7], load[7], bank[2], pay;
    AExtent ext[40]; uint32_t ne, cohorts, windows, occupied;
    uint8_t coh[F_CMAX]; uint32_t lastwin, dir_seen, run_end, list_end; uint64_t lastr;
} g_a;
/* HD_FATAL concatenates a literal tag in the enclave: keep the tag literal at each call site. */
#define a_need(yes, name) do { if (!(yes)) HD_FATAL(name); } while (0)
AControl::AControl() : ok(__atomic_exchange_n(&g_a.guard, 1u, __ATOMIC_SEQ_CST) == 0u) {}
AControl::~AControl() { if (ok) __atomic_store_n(&g_a.guard, 0u, __ATOMIC_SEQ_CST); }
static uint32_t a_depth(uint32_t n) {
    a_need(n >= 2u && n <= (1u << 23), "setup_a_shift");
    uint32_t d = 1; while ((1u << d) < n) d++; return d;
}
static uint64_t a_nodes(uint32_t d) { a_need(d <= 23u, "setup_a_shift"); return (2ull << d) - 1u; }
/* Register the entire supplied writable extent, not just the minimum used prefix. */
static void a_extent(const void *p, uint64_t n) {
    uintptr_t lo = (uintptr_t)p;
    a_need(n && n <= UINTPTR_MAX - lo && F_OUTSIDE(p, n), "setup_a_extent");
    uintptr_t hi = lo + (uintptr_t)n;
    for (uint32_t i = 0; i < g_a.ne; i++)
        a_need(hi <= g_a.ext[i].lo || lo >= g_a.ext[i].hi, "setup_a_alias");
    a_need(g_a.ne < 40u, "setup_a_extent_count"); g_a.ext[g_a.ne++] = {lo, hi};
}
static int a_admit(const uint32_t *words, uint32_t count) {
    AControl c; if (!c.ok) return 9;
    a_need(!g_a.admitted && __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) == L_NONE, "setup_a_admit_once");
    a_need(count == 27u && F_OUTSIDE(words, sizeof(APlan)), "setup_a_plan_length");
    APlan p; memcpy(&p, words, sizeof(p));
    a_need(p.version == 2u, "setup_a_version");
    a_need((p.S == 1u || p.S == 7u) && p.n >= 2u && (uint64_t)p.n * p.S <= UINT32_MAX &&
           p.total >= 2u * p.S && p.n == p.total / p.S + (p.total % p.S != 0u) &&
           p.L >= 1u && p.L <= 2u && p.D <= 23u && (uint64_t)p.n <= 4ull * a_nodes(p.D), "setup_a_geometry");
    /* The smallest shard must support every recursive map level, too. */
    uint32_t nn = p.total / p.S; for (uint32_t i = 0; i < p.L; i++) { nn = nn / 230u + (nn % 230u != 0u); a_need(nn >= 2u, "setup_a_map_geometry"); }
    a_need(p.N && p.N <= (1u << 15) && (uint64_t)p.N + p.C >= 2u &&
           (uint64_t)p.N + p.C <= F_FMAX && (uint64_t)p.N + p.C <= (1u << 17), "setup_a_capacity");
    a_need(p.alpha >= F_A_MIN_ALPHA && p.alpha <= 256u && p.split &&
           (uint64_t)p.alpha * p.split <= F_WMAX && p.lockstep <= 1u && p.epoch <= 0xFFFFFu,
           "setup_a_policy");
    a_need(p.U && p.U <= (1u << 24) && p.cohorts && p.cohorts <= F_CMAX &&
           p.ntops && p.ntops <= F_MAXTOPS - 8u && p.windows <= F_WMAX && p.windows <= p.U &&
           p.occupied <= p.C, "setup_a_counts");
    a_need(p.rr && p.rr <= T_RMAX && p.threshold, "setup_a_read_policy");
    a_need(p.dirs && (uint64_t)p.dirs * F_DIRPER >= p.U && p.lists &&
           (uint64_t)p.dir + p.dirs == p.list && (uint64_t)p.list + p.lists <= p.n &&
           p.next <= p.lists && p.bump <= p.limit && (uint64_t)p.limit <= (uint64_t)p.dir * p.S &&
           (uint64_t)p.stamps >= (uint64_t)p.n * p.S, "setup_a_layout");
    /* every run lies below limit in id space, so below ceil(limit / S) on each shard. A read of up to F_A_RUNREAD
     * blocks from there must end inside the smallest shard, or run_start's clamp would move it onto other blocks. */
    a_need(((uint64_t)p.limit + p.S - 1u) / p.S + F_A_RUNREAD <= p.total / p.S, "setup_a_run_margin");
    g_a.p = p; g_a.admitted = 1u; return 0;
}
int ecall_f_admit(const uint32_t *words, uint32_t count) { return a_admit(words, count); }
static void a_alloc(uint32_t q, uint32_t S, uint32_t n, uint32_t D, uint32_t L,
                    uint8_t *t0, uint64_t b0, uint8_t *t1, uint64_t b1, uint8_t *t2, uint64_t b2) {
    const APlan &p = g_a.p;
    a_need(g_a.admitted && __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) == L_NONE && q < p.S && S == p.S && /* Exact setup() stripe size; q and S are checked before division. */
           n == p.total / S + (q < p.total % S) && D == p.D && L == p.L,
           "setup_a_alloc_geometry");
    a_need(!g_a.alloc[q], "setup_a_alloc_once"); g_a.alloc[q] = 1u;
    uint8_t *tr[3] = {t0,t1,t2}; uint64_t by[3] = {b0,b1,b2}; uint32_t nn = n;
    for (uint32_t k = 0; k <= L; k++) {
        uint32_t d = k ? a_depth(nn) : D;
        /* BS = 8 bytes of ORAM metadata + 921 bytes of Data; auth overhead = 28. */
        a_need(by[k] >= a_nodes(d) * (4ull * (8u + F_REC) + 28u), "setup_a_tree_bytes");
        a_extent(tr[k], by[k]); nn = nn / 230u + (nn % 230u != 0u);
    }
    a_need(L == 2u || (!t2 && !b2), "setup_a_unused_tree");
}
static void a_alloc_done(uint32_t q) { g_a.alloc[q] = 2u; }
static void a_load(uint32_t q) {
    a_need(g_a.admitted && q < g_a.p.S && __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) == L_INIT, "setup_a_load_geometry");
    uint32_t e = 0;
    a_need(__atomic_compare_exchange_n(&g_a.load[q], &e, 1u, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST), "setup_a_load_once");
}
static void a_loaded(uint32_t q) { __atomic_store_n(&g_a.load[q], 2u, __ATOMIC_SEQ_CST); }
static void a_shards_done() {
    for (uint32_t q = 0; q < g_a.p.S; q++) a_need(__atomic_load_n(&g_a.load[q], __ATOMIC_SEQ_CST) == 2u, "setup_a_missing_shard");
}
static void a_rinit(uint32_t slot, uint8_t *host, uint64_t bytes, uint64_t n, uint32_t bpc) {
    a_shards_done();
    a_need(slot < 2u && n == g_f.F && bpc == 64u, "setup_a_r_geometry");
    a_need(!g_a.bank[slot] && !g_a.occupied, "setup_a_r_once");
    uint64_t chunks = (n + 2047u) / 2048u;
    a_need(chunks <= (1u << 14) && chunks * bpc <= (1u << 17) &&
           bytes >= chunks * (64u * 928u + 64u), "setup_a_r_bytes");
    a_extent(host, bytes); g_a.bank[slot] = 1u;
}
static void a_rready(uint32_t slot) { g_a.bank[slot] = 2u; }
static void a_payload(uint32_t i, uint32_t F, uint8_t *tree, uint64_t bytes) {
    a_shards_done();
    a_need(i == 0u && F == g_f.F && F >= 2u && F <= (1u << 17), "setup_a_payload_geometry");
    a_need(!g_a.pay && g_a.bank[0] == 2u && g_a.bank[1] == 2u, "setup_a_payload_once");
    a_need(bytes >= a_nodes(a_depth(F)) * (4ull * (8u + F_REC) + 28u), "setup_a_payload_bytes");
    a_extent(tree, bytes); g_a.pay = 1u;
}
static void a_payready() { g_a.pay = 2u; }
static void a_cfg(uint32_t rr, uint32_t thr, uint32_t force, const uint64_t *cs) {
    for(uint32_t q=0;q<g_a.p.S;q++) a_need(g_a.alloc[q] == 2u, "setup_a_missing_alloc");
    a_need(g_a.admitted && rr == g_a.p.rr && thr == g_a.p.threshold && !force, "setup_a_cfg_policy");
    a_need(F_OUTSIDE(cs, (uint64_t)g_a.p.stamps * 8u), "setup_a_cstamp_length");
    a_need(!((uintptr_t)cs % alignof(uint64_t)),"setup_a_cstamp_alignment");
}
static void a_init(uint32_t S, uint32_t N, uint32_t C, uint32_t alpha, uint32_t split, uint32_t U,
                   uint32_t nc, uint32_t nt, const uint32_t *tops, uint32_t dir, uint32_t dirs,
                   uint32_t list, uint32_t lists, uint32_t next, uint32_t limit, uint32_t bump,
                   uint32_t epoch, uint32_t lockstep, const uint8_t *di, const uint8_t *li,
                   const uint64_t *st, uint8_t *recs, uint8_t *rows, uint32_t *copy) {
    const APlan &p = g_a.p;
    a_need(S == p.S && N == p.N && C == p.C && alpha == p.alpha && split == p.split && U == p.U &&
           nc == p.cohorts && nt == p.ntops && dir == p.dir && dirs == p.dirs && list == p.list &&
           lists == p.lists && next == p.next && limit == p.limit && bump == p.bump && epoch == p.epoch &&
           lockstep == p.lockstep, "setup_a_init_agreement");
    for (uint32_t q = 0; q < S; q++) a_need(g_a.alloc[q] == 2u, "setup_a_missing_alloc");
    a_need(F_OUTSIDE(tops, (uint64_t)nt * 4u), "setup_a_tops_length"); memcpy(copy, tops, nt * 4u);
    for (uint32_t i = 0; i < nt; i++) {
        a_need(copy[i] && (i == 0u || copy[i] > copy[i-1u]) && copy[i] <= 0xFFFFFu,
               "setup_a_width");
        /* every class below the top is a power of two, so no ladder is finer than doubling */
        a_need(i + 1u == nt || (copy[i] & (copy[i] - 1u)) == 0u, "setup_a_ladder");
        uint64_t cm=((uint64_t)copy[i]+S-1u)/S, codes=(cm+T_CPB-1u)/T_CPB;
        if(copy[i]>=p.threshold) a_need(codes<=F_RUNMAX && codes+2u<=p.n,"setup_a_code_width");
        /* Eight supported future doubling classes, also used by the existing class capacity check. */
        a_need((uint64_t)copy[i] * 256u <= UINT32_MAX / S, "setup_a_growth");
    }
    a_need(!((uintptr_t)st % alignof(uint64_t)),"setup_a_stamp_alignment");
    a_extent(di, (uint64_t)dirs * 913u); a_extent(li, (uint64_t)lists * 920u);
    a_extent(st, (uint64_t)p.stamps * 8u); a_extent(g_t.cstamp, (uint64_t)p.stamps * 8u);
    a_extent(recs, (uint64_t)(C + N) * 937u); a_extent(rows, (uint64_t)N * 48u);
}
static bool a_width(uint32_t w) { for (uint32_t i=0; i<g_f.ntops; i++) if (g_f.tops[i] == w) return true; return false; }
/* Validate the already consumed directory/list bytes; this adds no ORAM access. */
static uint32_t t_asize(uint32_t w);
static FDirE a_directory(uint32_t ent) {
    a_need(ent < g_f.nU, "setup_a_entity");
    FDirE e; memcpy(&e, g_setup_dir + (uint64_t)(ent/F_DIRPER)*913u + (ent%F_DIRPER)*20u, sizeof(e));
    a_need(e.cohort < g_a.p.cohorts && a_width(e.w) && a_width(e.p) && e.p <= e.w &&
           e.size <= 0xFFFFFu && (uint64_t)e.start + t_asize(e.p) <= g_f.bump, "setup_a_directory");
    return e;
}
static void a_image_block(uint32_t q, uint32_t local, const uint8_t *rec) {
    if(q == 0u && local >= g_f.dir_lo && (uint64_t)local < (uint64_t)g_f.dir_lo+g_f.dir_blocks) {
        uint64_t base=(uint64_t)(local-g_f.dir_lo)*F_DIRPER;
        for(uint32_t j=0;j<F_DIRPER && base+j<g_f.nU;j++) {
            FDirE e; memcpy(&e,rec+8u+j*20u,sizeof(e));
            a_need(e.cohort<g_a.p.cohorts && a_width(e.w) && a_width(e.p) && e.p<=e.w &&
                   e.size<=0xFFFFFu && (uint64_t)e.start+t_asize(e.p)<=g_f.bump,"setup_a_directory");
            a_need(base+j==g_a.dir_seen && e.start==g_a.run_end,"setup_a_run_extent");
            g_a.dir_seen++; g_a.run_end=e.start+t_asize(e.p);
        }
    }
    if(q == 0u && local >= g_f.list_lo && (uint64_t)local < (uint64_t)g_f.list_lo+g_f.list_blocks) {
        for(uint32_t j=0;j<F_LISTPER;j++) { uint32_t e;memcpy(&e,rec+j*4u,4u);a_need(e==F_NOENT || e<g_f.nU,"setup_a_list_entity"); }
    }
}
static void a_cohort(uint32_t i, uint32_t w, uint32_t members, uint32_t blk, uint32_t len, uint32_t active) {
    a_need(i < g_a.p.cohorts && i == g_a.cohorts && !g_a.coh[i], "setup_a_cohort_once");
    /* under lockstep a whole-cohort move appends its pending members and every list entry to g_group, and a
     * lockstep cohort's members and list never change after setup, so members + len bounds the group for the store's life. */
    a_need(!g_a.p.lockstep || ((uint64_t)members + len <= F_GROUPCAP), "setup_a_lockstep_cohort");
    a_need(g_a.pay == 2u && a_width(w) && members <= g_f.nU && active <= members && len <= UINT32_MAX - (1u << 16) - F_LISTPER &&
           (uint64_t)blk + ((uint64_t)len + F_LISTPER - 1u) / F_LISTPER <= g_f.list_next,
           "setup_a_cohort_bounds");
    a_need(blk==g_a.list_end,"setup_a_list_extent");
    g_a.list_end=blk+(uint32_t)(((uint64_t)len+F_LISTPER-1u)/F_LISTPER);
    g_a.coh[i] = 1u; g_a.cohorts++;
}
static void a_window(uint32_t ent, uint32_t size, uint32_t cohort, uint32_t last) {
    a_need(g_a.windows < g_a.p.windows && ent < g_f.nU && cohort < g_a.p.cohorts && g_a.coh[cohort] &&
           size <= 0xFFFFFu, "setup_a_window_bounds");
    /* sim_state.py writes entity-sorted unique rows; epoch uses unsigned age k-last < window. */
    a_need(!g_a.windows || ent > g_a.lastwin, "setup_a_window_order");
    a_need(last < g_f.k && g_f.k - last < 10u, "setup_a_window_epoch");
    FDirE e=a_directory(ent);
    a_need(e.size==size && e.cohort==cohort,"setup_a_window_agreement");
    g_a.lastwin = ent; g_a.windows++;
}
static void a_row(uint32_t slot, uint32_t ent, uint32_t q, uint32_t cohort, uint32_t p) {
    a_need(g_a.pay == 2u && slot == g_a.occupied && slot < g_a.p.occupied && ent < g_f.nU &&
           cohort < g_a.p.cohorts && g_a.coh[cohort] && p <= q && q < 0xFFFFFu && a_width(p), "setup_a_row_bounds");
    uint64_t key = ((uint64_t)ent << 32) | q;
    a_need(!g_a.occupied || key > g_a.lastr, "setup_a_row_order");
    FDirE e=a_directory(ent);
    a_need(e.p==p && e.cohort==cohort && q<e.size,"setup_a_row_agreement");
    g_a.lastr = key; g_a.occupied++;
}
/* Native blocks are materialized lazily after setup. Real enclave loads always validate,
 * including the transient CLOSING state of a refused concurrent close. */
static bool a_check_image() {
#if defined(F_NATIVE) && !defined(F_A_IMAGE_EAGER)
    return __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) == L_INIT;
#else
    return true;
#endif
}
static void a_stamp(uint64_t st) {
    a_need(((uint32_t)st == F_NOENT && (st >> 32) == 0u) ||
           ((uint32_t)st < g_f.nU && (st >> 32) < 0xFFFFFu), "setup_a_stamp");
}
static void a_complete() {
    a_shards_done();
    a_need(g_a.pay == 2u && g_a.bank[0] == 2u && g_a.bank[1] == 2u, "setup_a_missing_storage");
    a_need(g_a.cohorts == g_a.p.cohorts, "setup_a_missing_cohort");
    a_need(g_a.dir_seen==g_f.nU && g_a.run_end==g_f.bump && g_a.list_end==g_f.list_next,"setup_a_image_completion");
    a_need(g_a.windows == g_a.p.windows, "setup_a_missing_window");
    a_need(g_a.occupied == g_a.p.occupied, "setup_a_missing_r");
}
