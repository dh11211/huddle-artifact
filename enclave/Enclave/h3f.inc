/* with live code masks; the update and the boundary as built.
 * queries run through a boundary on the entries and runs committed at its start.
 * per-entity code blocks and the two-tier read. A run allocated at a width p with more than rr blocks per
 * shard (t_has) is followed, on each shard, by ceil(cm / 36) code blocks holding the 25-byte codes of that shard's records in run order.
 * Every update makes one more access per shard, the code block's read-modify-write, real only when its record goes to a run with codes.
 * A move writes the new run's code blocks when the new width has them. Allocation sizes are a function of the width at allocation.
 * repairs against a host that controls scheduling. A stage publishes its
 * batch only after its sort, and a move's record mismatch aborts; mdone holds every shard's move claim; a query's steps are admitted
 * under a generation that the claim itself checks, published only once the directory read is done; entity ids are bounded before any
 * directory access; setup is one way (rr frozen before init, closed by r_done); masks are cleared before their phase is published.
 * Test and diagnostic entry points compile to a refusal unless F_TEST is defined; the deployed build leaves it off.
 * further repairs: setup sizes checked in 64 bits and the window slot taken
 * by compare-and-swap; version counters of R's slots and the buffer refuse to wrap; the records-only counting rule:
 * a per-cohort count of members with records, raised at the boundary from the epoch's first records, moved with members, compared with
 * alpha by splits, whole moves and forced flushes, and only members with records popped, empty ones put back at the list's front; a
 * full-form width or merge past their bounds is refused at configuration and at the directory step, never clamped.
 * Included at the end of bench_h3b.cpp under -DH3F, and by native.cpp under -DF_NATIVE, where the ORAM and the cipher are
 * stand-ins, so the logic can be replayed against sim_events.py away from the enclave.
 *
 * What is oblivious. The update's choice of run or R, its target and its tag are cmov. A boundary reads D and never a query.
 * Its two window sorts, the sorts of R's tags, the staged records' sort, the extraction and the compaction are fixed networks.
 * Selection, the pending table and the order of moves are plain code on enclave memory: they are in S(D), a function of D. */

#ifndef F_FMAX
#define F_FMAX   108000u        /* R's slots, F = C + N */
#endif
#ifndef F_WMAX
#define F_WMAX   (1u << 17)     /* window list + buffer + moved table */
#endif
#ifndef F_CMAX
#define F_CMAX   110000u        /* cohorts, |U| / alpha */
#endif
#ifndef F_MVMAX
#define F_MVMAX  (1u << 16)     /* moves in a boundary; also the moved table */
#endif
#ifndef F_STAGE
#define F_STAGE  12288u         /* records staged in the enclave at once, and the extraction's window */
#endif
#ifndef F_LEAF
#define F_LEAF   4096u          /* slots of R decrypted together at the leaves of the compaction */
#endif
#ifndef F_OLDMAX
#define F_OLDMAX (1u << 19)     /* directory rewrites in a boundary, a query's scan over them */
#endif
#ifndef F_FREEMAX
#define F_FREEMAX (1u << 16)
#endif
#ifndef F_RUNMAX
#define F_RUNMAX  216u          /* blocks per shard a full read makes (MAXC); the native stand-in, which reads no run, sets its own */
#endif
#ifndef F_MERGEMAX
#define F_MERGEMAX 1024u        /* the merge network's inputs */
#endif
#ifndef F_RCAND
#ifdef EVAL_K
#define F_RCAND ((uint64_t)EVAL_K)   /* R candidates per scan worker */
#else
#define F_RCAND ((uint64_t)RL * 32u)
#endif
#endif
#define F_EWIDTH 78             /* a full read or merge past its bound, refused */
#define F_T       10u           /* window of T boundaries */
#define F_DIRPER  45u
#define F_LISTPER 230u
#define F_CH      216u          /* blocks per shard moved between map lookups */
#ifndef F_NOENT
#define F_NOENT   0xFFFFFFFFu
#endif
#define F_MAXTOPS 40u
#define FL_OCC    1u
#define FL_TOMB   2u
#define FL_LEAVE  4u
#define F_TOMBMARK 0x544F4D42u

/* ---- configuration and layout. rr: records fetched per shard by the two-tier read; thr: the read is two-tier when W >= thr;
 * force (bench only): 1 always the full read, 2 always two-tier, for timing both forms at one width; cstamp: setup image of code blocks. ---- */
#define T_CPB 36u                /* codes per block */
#define T_CB  25u                /* bytes per code: 50 sub-quantizers of 4 bits */
#define T_LIVE_OFF (8u + T_CPB * T_CB) /* bytes 908..912, little-endian, low 36 bits */
#define T_LIVE_BYTES ((T_CPB + 7u) / 8u)
static_assert(T_LIVE_OFF == 908u && T_LIVE_OFF + T_LIVE_BYTES <= F_REC, "h3x: live mask layout");
/* c is always a public loop index. No address or branch depends on the selected slot or its bit. */
static uint32_t t_live_get(const uint8_t *cb, uint32_t c) {
    return (cb[T_LIVE_OFF + c / 8u] >> (c % 8u)) & 1u;
}
static void t_live_set(uint8_t *cb, uint32_t c, uint64_t keep, uint32_t live) {
    uint32_t bit = 1u << (c % 8u), old = cb[T_LIVE_OFF + c / 8u], val = old;
    hd_cmov_u32(keep, &val, (old & ~bit) | (live << (c % 8u)));
    cb[T_LIVE_OFF + c / 8u] = (uint8_t)val;
}
static void t_live_init(uint8_t *cb) {
    for (uint32_t b = 0; b < T_LIVE_BYTES; b++) cb[T_LIVE_OFF + b] = 0;
}
static uint32_t t_record_live(const uint8_t *rec) {
    uint32_t ent, mark; memcpy(&ent, rec + 8, 4); memcpy(&mark, rec + 16, 4);
    return (uint32_t)(hd_cmp_ne(ent, F_NOENT) & hd_cmp_ne(mark, F_TOMBMARK));
}
/* Shared by the enclave callback and native stand-in: the same access writes code and liveness. */
static void t_code_store(uint8_t *cb, uint64_t keep, uint32_t slot, const uint8_t *code, uint32_t live) {
    for (uint32_t c = 0; c < T_CPB; c++) {
        uint64_t hit = keep & hd_cmp_eq(c, slot);
        hd_cmov_buf(hit, cb + 8u + T_CB * c, code, T_CB);
        t_live_set(cb, c, hit, live);
    }
}
#ifndef T_RMAX
#define T_RMAX 128u
#endif
struct TCfg { uint32_t rr, thr, force; const uint64_t *cstamp; };
static TCfg g_t = {0u, 0u, 0u, nullptr};          /* no default rr; a load before ecall_t_cfg is refused */
/* the setup lifecycle, one way and outside g_f, which init clears. L_NONE until ecall_t_cfg freezes rr and thr; L_INIT after
 * ecall_f_init; L_CLOSING while ecall_f_r_done builds the lanes; L_RUN after it, when setup ecalls refuse and operations start. Setup
 * steps that may run at once (the per-shard loads) announce themselves in g_setin, and the close checks that none is inside. */
enum { L_NONE = 0, L_CFG = 1, L_INIT = 2, L_RUN = 3, L_CLOSING = 4 };
static uint32_t g_life, g_lifeclaim, g_setin;
static bool f_setup_enter(uint32_t allowed) {
    __atomic_fetch_add(&g_setin, 1u, __ATOMIC_SEQ_CST);
    if (!((allowed >> __atomic_load_n(&g_life, __ATOMIC_SEQ_CST)) & 1u)) { __atomic_fetch_sub(&g_setin, 1u, __ATOMIC_SEQ_CST); return false; }
    return true;
}
static void f_setup_exit(void) { __atomic_fetch_sub(&g_setin, 1u, __ATOMIC_SEQ_CST); }
FSetupG::FSetupG(uint32_t allowed) : ok(f_setup_enter(allowed)) {}
FSetupG::~FSetupG() { if (ok) f_setup_exit(); }
/* a host pointer an ecall writes through, or keeps for later writes, must lie outside the enclave (user_check arguments). */
#ifdef F_NATIVE
#define F_OUTSIDE(p, n) ((p) != nullptr)
#else
#define F_OUTSIDE(p, n) ((p) != nullptr && sgx_is_outside_enclave((p), (size_t)(n)))
#endif
/* the store runs only once setup has closed AND the post-setup pass has given every ORAM block a fresh leaf (f_z_ready, the
 * adapter's: bench_h3b.cpp's ecall_z_done in the enclave, always true in the native stand-in, which has no ORAM). Every query step
 * (f_q_enter) and every maintenance step (f_m_enter) asks here, so a query before the pass ends is refused. */
static bool f_z_ready(void);
static inline bool f_running(void) { return __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) == L_RUN && f_z_ready(); }

enum { PH_TAGSORT = 1, PH_PENDING, PH_COUNTERS, PH_CATCH, PH_WSORT, PH_SELECT, PH_LISTS, PH_FATE, PH_EXTRACT, PH_STAGESORT, PH_COMPACT, PH_LANES, PH_END };

struct FTag { uint64_t key; uint32_t cohort, p, slot, fl, mv, pid; };       /* 32 bytes; key = entity, q, or the slot. fl: flags, batch above bit 8.
                                                                                pid: the row's block in R's payload ORAM. Rows are F, ids are F: a row keeps its id
                                                                                through every sort and compaction, so the N rows at [C, F) always hold N free ids. */
struct FWin { uint64_t key; uint32_t ent, size, cohort, last, seq, kind; }; /* 32 bytes */
struct FRowB { uint32_t ent, cohort, size, kind; uint64_t seq; uint64_t pad; };
struct FDirE { uint32_t start, p, w, size, cohort; };
struct FCoh { uint32_t width, members, npend, ostart, list_blk, list_len, active; };   /* active, members with records */
struct FPe { uint32_t ent, size, p, cohort, mv_head, mv_tail, in_pass, pad; };
struct FMove { uint32_t ent, p0, w1, cohort, pe, next, so, sn, stage_off, nrec, batch, catchup, size; };
struct FMoved { uint32_t ent, cohort; };

struct FCfg {
    uint32_t S, N, C, F, alpha, split, nU, ncoh, ntops, tops[F_MAXTOPS], dir_lo, dir_blocks, list_lo, list_blocks, limit, bump, list_next;
    uint32_t k, wl, nmoves, nmoved, npe, nbatches, boundaries, spare, lockstep; uint64_t pos, mism, stale_total, passes_total, dirops, listops, passes_b; int64_t region;
    uint32_t uph, inb, bnext, bmi, bend, mmask, nrec_max;                 /* the order of the ecalls; all public */
    uint64_t umask, udone, dmask, ddone;                                  /* (update number << 8) | shard bits, as a query's step words */
    uint32_t qact, mbusy, in_sel;                                         /* a query's ecalls exclude a maintenance step's, either way round */
    uint32_t in_cmp, cyn, cytick, cytag, cybuild;                        /* the compaction's yield scope, its yields, swaps since the last, the tag pass, the bank built */
    uint32_t sclaim, mvclaim, mdone;                                      /* one caller per step; a shard's part counts once it has returned */
};
static FCfg g_f;
/* layout forms, on a width at allocation, which is in S(D). */
static inline uint32_t t_cm(uint32_t p) { return (p + g_f.S - 1u) / g_f.S; }
static inline uint32_t t_has(uint32_t p) { return t_cm(p) > g_t.rr; }
static inline uint32_t t_k(uint32_t p) { return (t_cm(p) + T_CPB - 1u) / T_CPB; }
static inline uint32_t t_asize(uint32_t p) { return t_has(p) ? g_f.S * (t_cm(p) + t_k(p)) : p; }
/* The same on a secret p, without a branch: division by the public S (1 or 7) and by 36, compiled to multiplies. */
static inline uint32_t t_cm_s(uint32_t p) { return div_s(p + g_f.S - 1u, g_f.S); }
struct FOld { uint32_t ent, start, p, w; };
static FOld g_old[F_OLDMAX];             /* each rewrite's entry before it, in order: the first for an entity is what the boundary found */
static uint32_t g_old_n, g_old_peak;
/* The query in progress. The directory's answer stays here: the host names neither the run nor the entity the later steps read. */
/* each step word is (generation << 8) | bits (S <= 7 shards, so 8 bits hold a mask; 56 bits of generation do not wrap). A step's claim is a compare-and-swap that also checks the generation, so a step
 * that passed its checks in one query cannot claim in the next; g_qready is the generation open to steps, 0 while none is. */
struct FQuery { uint32_t ent, start, p, w, nids; uint32_t ids[64]; uint32_t tt;
                uint64_t vec_e, vec_d, emask, edone, rmask, rdone, m_e, m_d, f_e, f2mask, f2done, f_d; };   /* f_d, the fetch's done word */
static FQuery g_q;
static uint64_t g_e_ref_r;                 /* Test only: reference checks whose entity had live records in R (stat 23) */
static uint64_t g_qready, g_qgen;
static uint32_t g_qinfl;                 /* steps admitted and not yet returned */
static uint32_t g_mu[MAXS];              /* the next block of the current move, per shard */
static FTag g_tag[F_FMAX] __attribute__((aligned(64)));
static FWin g_win[F_WMAX] __attribute__((aligned(64)));
static FCoh g_coh[F_CMAX];
static FPe  g_pe[F_FMAX];
static uint32_t g_ord[F_FMAX];
static FMove g_mv[F_MVMAX];
static FMoved g_moved[F_MVMAX];
#define F_GROUPCAP (F_FMAX + 1024u)              /* a lockstep cohort moves whole into g_group; admission bounds it (setup_a_lockstep_cohort) */
static uint32_t g_group[F_GROUPCAP], g_batch_end[256];
static uint64_t g_mk[F_FMAX + 1];
/* two banks of g_pid and of R's chunks (g_r[0] and g_r[1], each with its own version array). g_rbank names the live one; every reader
 * and writer of R's chunks and of g_pid takes the bank from it. The compaction rebuilds the other bank between yields and flips g_rbank once,
 * at its end, in the same step that clears g_old_n and ends the boundary. Versions are never reset under a key. */
static uint32_t g_pid[2][F_FMAX];        /* slot to payload id, for the query, read by a full vector scan */
static uint32_t g_rbank;
static uint32_t f_live_bank(void) { return __atomic_load_n(&g_rbank, __ATOMIC_SEQ_CST); }
#ifndef F_CYR
#define F_CYR F_LEAF                               /* swaps per compaction step between yields, a leaf's slots */
#endif
static uint32_t g_rv[F_FMAX];            /* per slot of R's records: writes so far, the seal's version */
static uint32_t g_bv[(1u << 15)];        /* per position of the update buffer */
static uint8_t  g_stage[F_STAGE][8u + F_REC + 7u] __attribute__((aligned(64)));
static uint64_t g_stmk[F_STAGE + 1];
static uint8_t  g_leaf[F_LEAF][F_REC] __attribute__((aligned(64)));
static uint32_t g_x[256], g_y[256], g_s[1u << 16];
static struct { uint32_t start, next; } g_free[F_FREEMAX];
static uint32_t g_free_used, g_free_head[F_MAXTOPS][MAXS];
static uint8_t *g_h_recs, *g_h_rows;     /* host memory: R's records and the update buffer, sealed at public positions */
static struct { uint32_t target; uint64_t in_run; uint32_t ent, q, kind, cohort, size, p; uint8_t rec[F_REC];
                uint32_t ctarget, cslot; uint64_t cin; uint8_t code[T_CB]; } g_u;   /* the code block's target, slot and mask */
static const uint8_t *g_setup_dir, *g_setup_list; static const uint64_t *g_setup_stamp;
/* Phase order, on public state only. A host that skips or repeats a phase is refused: an update's phases run in order and once per
 * shard, no update starts once pos has reached a boundary not yet run, and a query is refused inside an update or a boundary. */
enum { UP_IDLE, UP_DIR, UP_PAY, UP_TAGS, UP_DPAY };
#define F_EPHASE 77
/* the interleaving search (native.cpp --search): F_PT() is a pause point, at every phase check, claim and publish; F_ADMIT marks the
 * line after which an ecall does its work, where the search checks that the ecall's guard still holds and nothing that excludes it is
 * also admitted. Both are empty outside the native search. */
#ifndef F_PT
#define F_PT() ((void)0)
#endif
#ifndef F_ADMIT
#define F_ADMIT(k, a, b) ((void)0)
#endif
#ifndef F_YIELDWIN
#define F_YIELDWIN(x) ((void)0)
#endif
#ifndef F_CYPOINT
#define F_CYPOINT() ((void)0)
#endif
#ifndef F_WORKDONE
#define F_WORKDONE() ((void)0)
#endif
#define F_REQ(c) do { F_PT(); if (!(c)) return F_EPHASE; } while (0)
#define F_REQN(c) do { F_PT(); if (!(c)) return -(int)F_EPHASE; } while (0)
#define F_ONCE(mask, b) do { F_PT(); if ((__atomic_fetch_or(&(mask), 1u << (b), __ATOMIC_ACQ_REL) >> (b)) & 1u) return F_EPHASE; F_PT(); } while (0)
static inline uint32_t f_allshards(void) { return (1u << g_f.S) - 1u; }
static inline bool f_query_ok(void) { return __atomic_load_n(&g_f.uph, __ATOMIC_ACQUIRE) == UP_IDLE && !__atomic_load_n(&g_f.mbusy, __ATOMIC_SEQ_CST); }
#ifndef F_HOOK
#define F_HOOK(s) ((void)0)
#endif
/* Mutual exclusion against a host that calls both at once: each side announces itself, then looks. neither side runs before setup
 * has closed. */
static inline bool f_m_enter(void) {
    if (!f_running()) return false;
    __atomic_fetch_add(&g_f.mbusy, 1u, __ATOMIC_SEQ_CST);
    F_PT();
    if (__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST)) { __atomic_fetch_sub(&g_f.mbusy, 1u, __ATOMIC_SEQ_CST); return false; }
    F_PT();
    return true;
}
static inline void f_m_exit(void) { __atomic_fetch_sub(&g_f.mbusy, 1u, __ATOMIC_SEQ_CST); }
/* the query reads mbusy before the update's phase. A directory step sets its phase before it leaves, so a query that sees it gone
 * also sees the phase. */
static inline bool f_q_enter(void) {
    if (!f_running()) return false;
    if (__atomic_exchange_n(&g_f.qact, 1u, __ATOMIC_SEQ_CST)) return false;
    F_PT();
    uint32_t mb = __atomic_load_n(&g_f.mbusy, __ATOMIC_SEQ_CST);
    F_HOOK(12);
    uint32_t ph = __atomic_load_n(&g_f.uph, __ATOMIC_ACQUIRE);
    if (ph != UP_IDLE || mb) { __atomic_store_n(&g_f.qact, 0u, __ATOMIC_SEQ_CST); return false; }
    return true;
}
/* The query's end: no step may enter, every step but the caller's has returned, and only then are the query's fields cleared and
 * maintenance let in. self is 1 from the merge (the fetch before it), which is still in flight, and 0 from a caller holding no step. */
static void f_q_words_close(void);
static void f_q_close(uint32_t self) {
    __atomic_store_n(&g_qready, 0u, __ATOMIC_SEQ_CST);
    F_PT();
    f_q_words_close();                                    /* no step of this query can claim once its words carry no generation */
    F_PT();
    if (__atomic_load_n(&g_qinfl, __ATOMIC_SEQ_CST) != self) HD_FATAL("h3u_query_inflight");
    __atomic_store_n(&g_qinfl, 0u, __ATOMIC_SEQ_CST);
    g_q.ent = g_q.start = g_q.p = g_q.w = g_q.nids = g_q.tt = 0; memset(g_q.ids, 0, sizeof(g_q.ids));
    F_PT();
    __atomic_store_n(&g_f.qact, 0u, __ATOMIC_SEQ_CST);
}
static inline void f_q_exit(void) { f_q_close(0u); }
/* A step the host may call from two threads at once: the claim comes first and the phase check after it, so no step acts on a phase another
 * has since changed. Held through selection's yields, when only a query may run. */
struct FClaim {
    uint32_t *w; bool ok;
    explicit FClaim(uint32_t *w_) : w(w_), ok(__atomic_exchange_n(w_, 1u, __ATOMIC_SEQ_CST) == 0u) { F_PT(); }
    ~FClaim() { if (ok) __atomic_store_n(w, 0u, __ATOMIC_SEQ_CST); }
};
#include "setup_a.inc"
struct FShardClaim {
    uint32_t *w, bit; bool ok;
    FShardClaim(uint32_t *w_, uint32_t b) : w(w_), bit(1u << b), ok(!(__atomic_fetch_or(w_, bit, __ATOMIC_SEQ_CST) & bit)) { F_PT(); }
    ~FShardClaim() { if (ok) __atomic_fetch_and(w, ~bit, __ATOMIC_SEQ_CST); }
};
/* every shard's claim at once, only when no shard holds its own: mdone takes it, so no move part is between its checks and its
 * work while mdone frees the old run and resets the shard mask. */
struct FAllShards {
    uint32_t *w; bool ok;
    FAllShards(uint32_t *w_, uint32_t all) : w(w_), ok(false) { uint32_t z = 0; ok = __atomic_compare_exchange_n(w_, &z, all, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); F_PT(); }
    ~FAllShards() { if (ok) __atomic_store_n(w, 0u, __ATOMIC_SEQ_CST); }
};
/* Sets the shard's bit when its part has returned; entering is not finishing. */
struct FDone {
    uint64_t *m, bit;
    FDone(uint64_t *m_, uint32_t b) : m(m_), bit(1ull << b) {}
    ~FDone() { __atomic_fetch_or(m, bit, __ATOMIC_SEQ_CST); }
};
#define F_UDONE g_f.udone
#define F_DDONE g_f.ddone
/* A query's steps in their order, each once: the vector; every shard's read and every worker's R scan; the fetch; the merge. A step needs the
 * earlier ones returned, so when the merge ends the query no ecall of the query is still running. the fetch (R's shortlist and
 * its payload reads) comes before the merge, which takes the rescored shortlist and closes the query. */
/* the two-tier form replaces the shard's read by its code blocks (FQ_TC) and then its second fetch (FQ_TF); which form a query
 * takes is fixed at its directory read from W, and a step of the other form is refused. */
enum { FQ_VEC, FQ_ENT, FQ_R, FQ_MERGE, FQ_FETCH, FQ_TC, FQ_TF };
#define F_QGS 8u                                          /* the generation's shift in a step word */
/* A step word holds this generation and every bit of mask. */
static inline bool f_has(const uint64_t *w, uint64_t gen, uint64_t mask) {
    uint64_t v = __atomic_load_n(w, __ATOMIC_SEQ_CST);
    return (v >> F_QGS) == gen && (v & mask) == mask;
}
/* The claim: the bit set only if the word is still this generation's and the bit was clear, in one compare-and-swap. */
static inline bool f_once_g(uint64_t *w, uint64_t gen, uint32_t b) {
    uint64_t v = __atomic_load_n(w, __ATOMIC_SEQ_CST), bit = 1ull << b;
    F_PT();
    for (;;) {
        if ((v >> F_QGS) != gen || (v & bit)) return false;
        if (__atomic_compare_exchange_n(w, &v, v | bit, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return true;
    }
}
/* an update's shard claim, on a word of that update's number: a part that read its phase in one update cannot claim in the next. */
static inline bool f_once_op(uint64_t *w, uint64_t op, uint32_t b) {
    uint64_t v = __atomic_load_n(w, __ATOMIC_SEQ_CST), bit = 1ull << b, tag = op & ((1ull << (64 - F_QGS)) - 1u);
    F_PT();
    for (;;) {
        if ((v >> F_QGS) != tag || (v & bit)) return false;
        if (__atomic_compare_exchange_n(w, &v, v | bit, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return true;
    }
}
/* Every shard's bit set in this update's word. */
static inline bool f_all_op(const uint64_t *w, uint64_t op) {
    uint64_t v = __atomic_load_n(w, __ATOMIC_SEQ_CST), tag = op & ((1ull << (64 - F_QGS)) - 1u);
    return (v >> F_QGS) == tag && (v & 0xffu) == f_allshards();
}
static inline uint64_t f_opw(uint64_t op) { return (op & ((1ull << (64 - F_QGS)) - 1u)) << F_QGS; }
/* A step's return: inflight first, then its done bit, so that once the fetch is admitted every other step has left the count. */
static inline void f_mark(uint64_t *w, uint64_t gen, uint32_t b) {
    uint64_t v = __atomic_fetch_or(w, 1ull << b, __ATOMIC_SEQ_CST);
    if ((v >> F_QGS) != gen) HD_FATAL("h3u_query_step_stale");
}
static bool f_qs_enter(int k, uint32_t b, uint64_t *genp) {
    uint64_t gen = __atomic_load_n(&g_qready, __ATOMIC_ACQUIRE);
    if (!gen || !__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST)) return false;
    F_HOOK(17);                                           /* a host may hold the step here, before its prerequisites are read */
    if ((k == FQ_ENT || k == FQ_TC || k == FQ_TF || k == FQ_R) && b >= g_f.S) return false;
    uint64_t all = f_allshards();
    bool pre = false; uint64_t *w = nullptr; uint32_t bit = 0;
    switch (k) {
        case FQ_VEC: pre = true; w = &g_q.vec_e; break;
        case FQ_ENT: pre = !g_q.tt && f_has(&g_q.vec_d, gen, 1u); w = &g_q.emask; bit = b; break;
        case FQ_TC: pre = g_q.tt && f_has(&g_q.vec_d, gen, 1u); w = &g_q.emask; bit = b; break;
        case FQ_TF: pre = g_q.tt && f_has(&g_q.edone, gen, 1ull << b); w = &g_q.f2mask; bit = b; break;
        case FQ_R: pre = f_has(&g_q.vec_d, gen, 1u); w = &g_q.rmask; bit = b; break;
        case FQ_FETCH: pre = f_has(&g_q.edone, gen, all) && f_has(&g_q.rdone, gen, all) && (!g_q.tt || f_has(&g_q.f2done, gen, all)); w = &g_q.f_e; break;
        case FQ_MERGE: pre = f_has(&g_q.f_d, gen, 1u); w = &g_q.m_e; break;   /* after the fetch */
        default: return false;
    }
    if (!pre) return false;
    F_HOOK(9);                                            /* a host may hold the step here, between its checks and its claim */
    if (!f_once_g(w, gen, bit)) return false;
    __atomic_fetch_add(&g_qinfl, 1u, __ATOMIC_SEQ_CST);
    *genp = gen;
    F_ADMIT(14, (uint32_t)k | (b << 8), gen);
    return true;
}
static void f_qs_exit(int k, uint32_t b, uint64_t gen) {
    if (k == FQ_MERGE) {                                  /* the merge ends the query itself (f_q_close); this is for a merge that did not */
        if (__atomic_load_n(&g_qready, __ATOMIC_SEQ_CST) == gen) __atomic_fetch_sub(&g_qinfl, 1u, __ATOMIC_SEQ_CST);
        return;
    }
    __atomic_fetch_sub(&g_qinfl, 1u, __ATOMIC_SEQ_CST);
    switch (k) {
        case FQ_VEC: f_mark(&g_q.vec_d, gen, 0); break;
        case FQ_ENT: case FQ_TC: f_mark(&g_q.edone, gen, b); break;
        case FQ_TF: f_mark(&g_q.f2done, gen, b); break;
        case FQ_R: f_mark(&g_q.rdone, gen, b); break;
        case FQ_FETCH: f_mark(&g_q.f_d, gen, 0); break;
        default: break;
    }
}
/* A closed query's words: generation 0, which no query has, so no step's claim or prerequisite holds. */
static void f_q_words_close(void) {
    uint64_t *ws[] = {&g_q.vec_e, &g_q.vec_d, &g_q.emask, &g_q.edone, &g_q.rmask, &g_q.rdone, &g_q.m_e, &g_q.m_d, &g_q.f_e, &g_q.f2mask, &g_q.f2done, &g_q.f_d};
    for (uint64_t *w : ws) __atomic_store_n(w, 0u, __ATOMIC_SEQ_CST);
}
/* A new query's words, all of a fresh generation with no bit set; called with qact held and no step in flight. */
static uint64_t f_q_words(void) {
    uint64_t gen = ++g_qgen;                              /* 0 means no query; 56 bits do not wrap in any run */
    uint64_t z = gen << F_QGS;
    uint64_t *ws[] = {&g_q.vec_e, &g_q.vec_d, &g_q.emask, &g_q.edone, &g_q.rmask, &g_q.rdone, &g_q.m_e, &g_q.m_d, &g_q.f_e, &g_q.f2mask, &g_q.f2done, &g_q.f_d};
    for (uint64_t *w : ws) __atomic_store_n(w, z, __ATOMIC_SEQ_CST);
    return gen;
}
/* Selection stops here between whole ORAM accesses, and a query may run. It holds nothing a query touches. */
static inline void f_yield(void) {
    if (!g_f.in_sel) return;
    g_f.in_sel = 0;
    f_m_exit();
    F_YIELDWIN(1);                                        /* the search: selection holds nothing a query touches from here */
    F_PT();
    ocall_f_yield();
    F_YIELDWIN(0);
    if (!f_m_enter()) HD_FATAL("h3g_query_open_at_resume");
    g_f.in_sel = 1;
}
/* the compaction stops here between whole steps, and a query may run. It keeps the step claim (sclaim) across the yield, as selection
 * does, so no second compaction, selection, move or update starts on half-permuted slots; it holds nothing a query reads: queries read
 * the live bank of R's chunks and g_pid, the directory with g_old and the runs, none of which the compaction writes before the flip. Called
 * only after a leaf is stored, after a range of F_CYR swaps, and after a chunk of the other bank is sealed and copied out, so worker 0's
 * buffer and cipher state, which a query's scan reuses, carry nothing across it. */
static inline void f_cyield(void) {
    if (!g_f.in_cmp) return;
    g_f.cytick = 0;
    g_f.in_cmp = 0;
    f_m_exit();
    F_YIELDWIN(1);                                        /* the search: the compaction holds nothing a query touches from here */
    F_HOOK(21);                                           /* the hostile test: a call made at a compaction yield */
    F_PT();
    F_CYPOINT();                                          /* the native check: whole queries here, each answer against the boundary's */
    ocall_f_yield();
    F_YIELDWIN(0);
    if (!f_m_enter()) HD_FATAL("h3g_query_open_at_resume");
    g_f.in_cmp = 1;
    g_f.cyn++;
}
/* One swap of a compaction pass; a yield after every F_CYR, so the steps are fixed by F. */
static inline void f_cytick(void) { if (g_f.in_cmp && ++g_f.cytick >= F_CYR) f_cyield(); }
#define F_ST(i) (g_stage[i])
#define F_STELEM ((size_t)sizeof(g_stage[0]))

#ifdef F_EVENTS
#define FEV(t, a, b, c, d, e, f, g, h) f_event((uint32_t)(t), (uint32_t)(a), (uint32_t)(b), (uint32_t)(c), (uint32_t)(d), (uint32_t)(e), (uint32_t)(f), (uint32_t)(g), (uint32_t)(h))
#else
#define FEV(t, a, b, c, d, e, f, g, h) ((void)0)
#endif

/* ---- networks ---- */
static inline void f_cs32(uint64_t c, void *a, void *b) {
#if defined(__AVX2__)
    const __m256i m = _mm256_set1_epi64x(-(int64_t)c);
    __m256i x = _mm256_load_si256((const __m256i *)a), y = _mm256_load_si256((const __m256i *)b);
    __m256i d = _mm256_and_si256(_mm256_xor_si256(x, y), m);
    _mm256_store_si256((__m256i *)a, _mm256_xor_si256(x, d));
    _mm256_store_si256((__m256i *)b, _mm256_xor_si256(y, d));
#else
    uint64_t *x = (uint64_t *)a, *y = (uint64_t *)b, m = 0 - c;
    for (int i = 0; i < 4; i++) { uint64_t d = (x[i] ^ y[i]) & m; x[i] ^= d; y[i] ^= d; }
#endif
}
static inline uint32_t f_gp2(uint32_t n) { uint32_t k = 1; while ((k << 1) < n) k <<= 1; return k; }
/* Batcher's bitonic network for any n, ascending: public in n. 32-byte rows with the key first. */
template <class T> static void f_merge32(T *a, uint32_t n, uint64_t up) {
    if (n <= 1) return;
    uint32_t m = f_gp2(n);
    for (uint32_t i = 0; i < n - m; i++) {
        uint64_t x = a[i].key, y = a[i + m].key, gt = (uint64_t)(x > y), lt = (uint64_t)(x < y);
        f_cs32((up & gt) | ((up ^ 1u) & lt), &a[i], &a[i + m]);
    }
    f_merge32(a, m, up); f_merge32(a + m, n - m, up);
}
template <class T> static void f_sort32(T *a, uint32_t n, uint64_t up) {
    if (n <= 1) return;
    uint32_t m = n / 2;
    f_sort32(a, m, up ^ 1u); f_sort32(a + m, n - m, up);
    f_merge32(a, n, up);
}
/* The same network over staged records, key in the first 8 bytes. */
static inline uint64_t f_stkey(uint32_t i) { uint64_t k; memcpy(&k, F_ST(i), 8); return k; }
static void f_st_merge(uint32_t lo, uint32_t n, uint64_t up) {
    if (n <= 1) return;
    uint32_t m = f_gp2(n);
    for (uint32_t i = lo; i < lo + n - m; i++) {
        uint64_t x = f_stkey(i), y = f_stkey(i + m), gt = (uint64_t)(x > y), lt = (uint64_t)(x < y);
        hd_cswap_buf((up & gt) | ((up ^ 1u) & lt), F_ST(i), F_ST(i + m), F_STELEM);
    }
    f_st_merge(lo, m, up); f_st_merge(lo + m, n - m, up);
}
static void f_st_sort(uint32_t lo, uint32_t n, uint64_t up) {
    if (n <= 1) return;
    uint32_t m = n / 2;
    f_st_sort(lo, m, up ^ 1u); f_st_sort(lo + m, n - m, up);
    f_st_merge(lo, n, up);
}

/* Order-preserving compaction (ORCompact, Sasy et al., CCS 2022; the code base's hd_or_compact.cpp) of elements in memory,
 * positions given relative to a mark-prefix array and to the buffer's first position. */
struct FMem { uint8_t *d; size_t elem; size_t b0; const uint64_t *mk; };
static inline size_t f_fp2(size_t n) { size_t p = 1; while ((p << 1) <= n) p <<= 1; return p; }
static inline uint8_t *f_mp(const FMem &M, size_t i) { return M.d + (i - M.b0) * M.elem; }
static void f_moff(const FMem &M, size_t base, size_t n, size_t z) {
    size_t half = n >> 1, mid = base + half;
    uint64_t mv = M.mk[mid], m = mv - M.mk[base];
    if (n == 2) {
        uint64_t rv = M.mk[mid + 1] - mv;
        hd_cswap_buf((hd_cmp_eq(m, 0) & hd_cmp_ne(rv, 0)) ^ hd_cmp_ne((uint64_t)z, 0), f_mp(M, base), f_mp(M, mid), M.elem);
        if (g_f.cytag) f_cytick();                       /* the tag compaction's steps */
        return;
    }
    size_t zl = z & (half - 1), zr = (z + (size_t)m) & (half - 1);
    f_moff(M, base, half, zl); f_moff(M, mid, half, zr);
    uint64_t s = hd_cmp_ae((uint64_t)(zl + (size_t)m), (uint64_t)half) ^ hd_cmp_ae((uint64_t)z, (uint64_t)half);
    for (size_t i = 0; i < half; i++) {
        hd_cswap_buf(s ^ hd_cmp_ae((uint64_t)i, (uint64_t)zr), f_mp(M, base + i), f_mp(M, mid + i), M.elem);
        if (g_f.cytag) f_cytick();
    }
}
static void f_mcompact(const FMem &M, size_t base, size_t n) {
    if (n <= 1) return;
    size_t n1 = f_fp2(n), n2 = n - n1;
    if (!n2) { f_moff(M, base, n, 0); return; }
    uint64_t m = M.mk[base + n2] - M.mk[base];
    f_mcompact(M, base, n2);
    f_moff(M, base + n2, n1, (n1 - n2 + (size_t)m) & (n1 - 1));
    for (size_t i = 0; i < n2; i++) {
        hd_cswap_buf(hd_cmp_ae((uint64_t)i, m), f_mp(M, base + i), f_mp(M, base + n1 + i), M.elem);
        if (g_f.cytag) f_cytick();
    }
}

/* ---- host slots ---- */
static inline uint8_t *f_recp(uint32_t slot) { return g_h_recs + (uint64_t)slot * (F_REC + 16u); }
static void f_rec_read(uint32_t slot, uint8_t *out) {
    F_TR(0xE001u, slot, 0);
    if (f_open_rec(0x5e3bc000u, slot, g_rv[slot], f_recp(slot), F_REC, out)) HD_FATAL("h3f_rec_auth");
}
static void f_rec_write(uint32_t slot, const uint8_t *in) {
    F_TR(0xE001u, slot, 1);
    if (g_rv[slot] == UINT32_MAX) HD_FATAL("h3v_slot_version");   /* a wrapped version would let an old seal authenticate */
    g_rv[slot]++;
    if (f_seal_rec(0x5e3bc000u, slot, g_rv[slot], in, F_REC, f_recp(slot))) HD_FATAL("h3f_rec_seal");
}

/* ---- directory and member lists, through shard 0's ORAM ---- */
enum { OP_READ, OP_INSERT, OP_SET, OP_POP, OP_MOVE };
struct FDirCtx { uint32_t idx, op, g, dest, w, taken, mv; FDirE old; uint32_t good; };
static uint32_t f_alloc_run(uint32_t w, uint32_t r);
static void f_free_run(uint32_t start, uint32_t w);
static void f_dir_fn(uint8_t *data, void *vctx) {
    FDirCtx *x = (FDirCtx *)vctx;
    FDirE e, o; memset(&o, 0, sizeof(o));
    for (uint32_t i = 0; i < F_DIRPER; i++) {
        memcpy(&e, data + 8u + 20u * i, 20);
        uint64_t m = hd_cmp_eq(i, x->idx);
        hd_cmov_u32(m, &o.start, e.start); hd_cmov_u32(m, &o.p, e.p); hd_cmov_u32(m, &o.w, e.w);
        hd_cmov_u32(m, &o.size, e.size); hd_cmov_u32(m, &o.cohort, e.cohort);
    }
    x->old = o;
    FDirE n = o;
    if (x->op == OP_INSERT) n.size = o.size + 1u;      /* every insert: the only op whose values a query's host must not learn */
    else if (x->op == OP_SET) { x->good = o.cohort == x->g; if (x->good) { n.cohort = x->dest; n.w = x->w; } }
    else if (x->op == OP_POP) {
        x->good = o.cohort == x->g && o.size <= o.w && !x->taken;
        x->good &= o.size > 0u;                          /* only a member with records is taken */
        if (x->good) { n.cohort = x->dest; n.w = x->w; }
    }
    else if (x->op == OP_MOVE) {                        /* the run's new start keeps its residue, so each record stays on its shard */
        FMove &m = g_mv[x->mv];
        m.so = o.start; m.p0 = o.p; m.size = o.size;
        m.sn = f_alloc_run(m.w1, o.start % g_f.S);
        n.start = m.sn; n.p = m.w1; n.w = m.w1; n.cohort = m.cohort;
    }
    for (uint32_t i = 0; i < F_DIRPER; i++) {
        memcpy(&e, data + 8u + 20u * i, 20);
        uint64_t m = hd_cmp_eq(i, x->idx);
        hd_cmov_u32(m, &e.start, n.start); hd_cmov_u32(m, &e.p, n.p); hd_cmov_u32(m, &e.w, n.w);
        hd_cmov_u32(m, &e.size, n.size); hd_cmov_u32(m, &e.cohort, n.cohort);
        memcpy(data + 8u + 20u * i, &e, 20);
    }
}
static FDirE f_dir(uint32_t ent, FDirCtx &x) {
    /* the adapter's own bound, behind every entry point's refusal; init holds nU within the directory's blocks */
    if (ent >= g_f.nU) HD_FATAL("h3u_entity_range");
    x.idx = ent % F_DIRPER;
    g_f.dirops++;
    f_block(g_f.dir_lo + ent / F_DIRPER, f_dir_fn, &x);
    if (g_f.inb && x.op != OP_READ) {
        if (g_old_n >= F_OLDMAX) HD_FATAL("h3g_old_table");
        FOld &h = g_old[g_old_n++];
        h.ent = ent; h.start = x.old.start; h.p = x.old.p; h.w = x.old.w;
        if (g_old_n > g_old_peak) g_old_peak = g_old_n;
    }
    f_yield();
    return x.old;
}
struct FListCtx { const uint32_t *in; uint32_t *out; };
static void f_list_fn(uint8_t *data, void *v) {
    FListCtx *x = (FListCtx *)v;
    if (x->out) memcpy(x->out, data, F_LISTPER * 4u);
    if (x->in) memcpy(data, x->in, F_LISTPER * 4u);
}

/* ---- run allocation: a free list per (width, residue), then a bump pointer ---- */
static uint32_t f_top_idx(uint32_t w) {
    for (uint32_t i = 0; i < g_f.ntops; i++) if (g_f.tops[i] == w) return i;
    HD_FATAL("h3f_width_not_a_class");
    return 0;
}
static uint32_t f_alloc_run(uint32_t w, uint32_t r) {
    uint32_t t = f_top_idx(w), h = g_free_head[t][r];
    if (h) { g_free_head[t][r] = g_free[h].next; return g_free[h].start; }
    while (g_f.bump % g_f.S != r) g_f.bump++;
    uint32_t s = g_f.bump;
    g_f.bump += t_asize(w);                              /* the run and, past rr blocks per shard, its code blocks */
    if (g_f.bump > g_f.limit) HD_FATAL("h3f_id_space");
    return s;
}
static void f_free_run(uint32_t start, uint32_t w) {
    if (g_free_used + 1u >= F_FREEMAX) return;           /* the ids are lost, which only costs capacity */
    uint32_t t = f_top_idx(w), r = start % g_f.S, i = ++g_free_used;
    g_free[i].start = start; g_free[i].next = g_free_head[t][r]; g_free_head[t][r] = i;
}

#ifdef T_LME
/* Host images are pinned by the app until setup closes; no enclave-sized copy. */
static const uint8_t *g_lme_img;
static const uint32_t *g_lme_first;
static uint64_t g_lme_nrec, g_lme_code_bad;
static uint32_t g_lme_nent;
/* R record u of history e, from the image (ecall_f_r, setup only) */
static void t_lme_r_rec(uint32_t e, uint32_t u, uint8_t *out) {
    if (!g_lme_img) return;
    if (e >= g_lme_nent) HD_FATAL("h3x_lme_ent");
    uint32_t lo = g_lme_first[e], hi = g_lme_first[e + 1u];
    if (lo > hi || hi > g_lme_nrec || u >= hi - lo) HD_FATAL("e_lme_r_row");
    uint8_t row[792]; memcpy(row, g_lme_img + ((uint64_t)lo + u) * 792u, sizeof(row));
    memcpy(out + F_VOFF, row, EMB);
    rec_seal_code(out);
    __atomic_fetch_add(&g_lme_code_bad, (uint64_t)(memcmp(out + F_COFF, row + EMB, 24u) != 0), __ATOMIC_RELAXED);
}
static void t_lme_setup_rec(uint32_t gid, uint8_t *out) {
    make_record(gid, out);
    if (!g_lme_img || !g_setup_stamp) return;
    if (!F_OUTSIDE(&g_setup_stamp[gid], 8u)) HD_FATAL("h3x_lme_stamp");
    uint64_t stamp = g_setup_stamp[gid];
    uint32_t e = (uint32_t)stamp, u = (uint32_t)(stamp >> 32);
    if (e == F_NOENT) return;
    if (e >= g_lme_nent) HD_FATAL("h3x_lme_ent");
    uint32_t lo = g_lme_first[e], hi = g_lme_first[e + 1u];
    if (lo > hi || hi > g_lme_nrec) HD_FATAL("h3x_lme_first");
    if (u >= hi - lo) return;
    uint8_t row[792]; memcpy(row, g_lme_img + ((uint64_t)lo + u) * 792u, sizeof(row));
    memcpy(out + F_VOFF, row, EMB);
    rec_seal_code(out);
    __atomic_fetch_add(&g_lme_code_bad, (uint64_t)(memcmp(out + F_COFF, row + EMB, 24u) != 0), __ATOMIC_RELAXED);
}
#endif
/* ---- setup, not oblivious ---- */
/* R's slots C + N, summed in 64 bits so that no pair of setup arguments wraps past the check */
static inline uint64_t f_cn(uint32_t C, uint32_t N) {
    return (uint64_t)C + N;
}
int ecall_f_init(uint32_t S, uint32_t N, uint32_t C, uint32_t alpha, uint32_t split, uint32_t nU, uint32_t ncoh, uint32_t ntops, const uint32_t *tops,
                 uint32_t dir_lo, uint32_t dir_blocks, uint32_t list_lo, uint32_t list_blocks, uint32_t list_next, uint32_t limit, uint32_t bump,
                 uint32_t k, uint32_t lockstep, const uint8_t *dirblk, const uint8_t *listblk, const uint64_t *stamp, uint8_t *recs, uint8_t *rows) {
    /* once, after ecall_t_cfg has frozen rr, and never again */
    FClaim lc(&g_lifeclaim); if (!lc.ok) return 1;
    if (__atomic_load_n(&g_life, __ATOMIC_SEQ_CST) != L_CFG) return 3;
    if (f_cn(C, N) > F_FMAX || N > (1u << 15) || ncoh > F_CMAX || ntops > F_MAXTOPS - 8u || alpha > 256u || S > 32u) return 1;   /* g_x and g_y hold alpha */
    if (N == 0u) return 1;                               /* pos % N is taken on every update */
    if (S == 0u || S > MAXS || (uint64_t)nU > (uint64_t)dir_blocks * F_DIRPER) return 1;            /* every entity has a directory slot */
    if (!F_OUTSIDE(recs, ((uint64_t)C + N) * (F_REC + 16u)) || !F_OUTSIDE(rows, (uint64_t)N * (sizeof(FRowB) + 16u))) return 1;   /* written for the store's life */
    /* and every setup image it reads, so an image pointed into the enclave cannot copy enclave memory into the store */
    if (!F_OUTSIDE(tops, (uint64_t)ntops * 4u + 4u) || !F_OUTSIDE(dirblk, (uint64_t)dir_blocks * 913u) || !F_OUTSIDE(listblk, (uint64_t)list_blocks * F_LISTPER * 4u)) return 1;
    if (stamp && !F_OUTSIDE(stamp, 8u)) return 1;
    /* a full read makes ceil(W / S) blocks per shard for every W below thr, and the merge takes S such parts (or S times rr
     * in the two-tier form) and S R workers' candidates. A threshold under which either could pass its bound is refused here, where S is
     * known, so no query is ever cut to fit. */
    {
        uint64_t wf = g_t.thr ? (uint64_t)g_t.thr - 1u : 0u, cmf = (wf + S - 1u) / S, part = cmf > g_t.rr ? cmf : (uint64_t)g_t.rr;
        if (cmf > F_RUNMAX || (uint64_t)S * part + (uint64_t)S * F_RCAND > F_MERGEMAX) return 4;
        (void)part;
    }
#ifdef T_LME
    if (g_lme_img && g_lme_nent != nU) return 1;
#endif
    AControl ac; if (!ac.ok) return 9;
    uint32_t acopy[F_MAXTOPS];
    a_init(S,N,C,alpha,split,nU,ncoh,ntops,tops,dir_lo,dir_blocks,list_lo,list_blocks,list_next,limit,bump,k,lockstep,dirblk,listblk,stamp,recs,rows,acopy);
    pq_init();  /* serialized init, before any setup record is written */
    memset(&g_f, 0, sizeof(g_f));
    g_f.S = S; g_f.N = N; g_f.C = C; g_f.F = (uint32_t)((uint64_t)C + N); g_f_F = g_f.F; g_f.alpha = alpha; g_f.split = split; g_f.nU = nU; g_f.ncoh = ncoh; g_f.ntops = ntops;
    memcpy(g_f.tops, acopy, ntops * 4u);                 /* bounds-ok: ntops is at most 32 by the size check above */
    g_f.dir_lo = dir_lo; g_f.dir_blocks = dir_blocks; g_f.list_lo = list_lo; g_f.list_blocks = list_blocks; g_f.list_next = list_next;
    g_f.limit = limit; g_f.bump = bump; g_f.k = k; g_f.lockstep = lockstep;
    g_setup_dir = dirblk; g_setup_list = listblk; g_setup_stamp = stamp; g_h_recs = recs; g_h_rows = rows;
    g_rbank = 0;
    for (uint32_t i = 0; i < g_f.F; i++) { g_tag[i].key = UINT64_MAX; g_tag[i].slot = i; g_tag[i].fl = 0; g_tag[i].pid = i; g_pid[0][i] = i; g_pid[1][i] = i; }
    __atomic_store_n(&g_life, L_INIT, __ATOMIC_SEQ_CST);
    return 0;
}
/* setup: depth, threshold and the code blocks' setup image, before the load. the first call, and only it, sets rr, thr and the
 * image, under the setup claim; rr fixes the layout and thr the read's form, and init refuses until they are set. A test build keeps
 * the bench's force switch (always full, always two-tier) once the store runs, with rr and thr unchanged; the deployed build has none. */
int ecall_t_cfg(uint32_t rr, uint32_t thr, uint32_t force, const uint64_t *cstamp) {
    FClaim lc(&g_lifeclaim); if (!lc.ok) return 1;
    uint32_t life = __atomic_load_n(&g_life, __ATOMIC_SEQ_CST);
    if (life == L_NONE) {
        F_HOOK(11);
        if (rr == 0u || rr > T_RMAX || force > 2u) return 1;
#ifndef F_TEST
        if (force) return 1;
#endif
        AControl ac; if (!ac.ok) return 9;
        a_cfg(rr, thr, force, cstamp);
        g_t.rr = rr; g_t.thr = thr; g_t.force = force; g_t.cstamp = cstamp;
        __atomic_store_n(&g_life, L_CFG, __ATOMIC_SEQ_CST);
        return 0;
    }
#ifdef F_TEST
    if (life == L_RUN && rr == g_t.rr && thr == g_t.thr && force <= 2u && !cstamp) { __atomic_store_n(&g_t.force, force, __ATOMIC_SEQ_CST); return 0; }
#endif
    return 2;
}
/* Called by the load for every block: directory and list blocks come from the setup image, a run block gets its stamp. */
static void f_setup_block(uint32_t q, uint32_t local, uint8_t *rec) {
    a_need(q < g_a.p.S && local < g_a.p.n, "setup_a_block_bounds");
    if (q == 0 && local >= g_f.dir_lo && local < g_f.dir_lo + g_f.dir_blocks) { memcpy(rec + 8, g_setup_dir + (uint64_t)(local - g_f.dir_lo) * 913u, 913u); if (a_check_image()) a_image_block(q,local,rec); return; }
    if (q == 0 && local >= g_f.list_lo && local < g_f.list_lo + g_f.list_blocks) { memcpy(rec, g_setup_list + (uint64_t)(local - g_f.list_lo) * F_LISTPER * 4u, F_LISTPER * 4u); if (a_check_image()) a_image_block(q,local,rec); return; }
    if (g_t.cstamp) {                                    /* a code block, (start << 32) | p of its run; the codes of the shard's records */
        if (!F_OUTSIDE(&g_t.cstamp[(uint64_t)local * g_f.S + q], 8u)) HD_FATAL("h3u_setup_image");   /* the image's length is not given, so each read is checked */
        uint64_t cs = g_t.cstamp[(uint64_t)local * g_f.S + q];
        if (cs != UINT64_MAX) {
            uint32_t start = (uint32_t)(cs >> 32), p = (uint32_t)cs, S = g_f.S;
            if (a_check_image())
                a_need(p && a_width(p) && t_has(p) && (uint64_t)start + t_asize(p) <= g_f.bump, "setup_a_code_extent");
            uint32_t cm = t_cm(p);
            uint32_t d = (q + S - start % S) % S, lo_r = (start + d) / S, j = local - lo_r - cm;
            uint32_t pq = p > d ? (p - d + S - 1u) / S : 0u;
            if (local < lo_r + cm || j >= t_k(p)) HD_FATAL("h3t_setup_code_block");
            memset(rec + 4, 0, F_REC - 4u);
            t_live_init(rec);
            uint8_t body[F_REC], code[T_CB];
            for (uint32_t c = 0; c < T_CPB; c++) {
                uint32_t u = T_CPB * j + c;
                if (u >= pq) break;
                t_setup_rec(start + d + S * u, body); t_code_of(body, code);
                memcpy(rec + 8u + T_CB * c, code, T_CB);
                uint32_t gid = start + d + S * u;
                uint32_t live = 0;
                if (g_setup_stamp) {
                    if (!F_OUTSIDE(&g_setup_stamp[gid], 8u)) HD_FATAL("h3x_setup_live_image");
                    uint64_t st = g_setup_stamp[gid]; a_stamp(st);
                    live = (uint32_t)hd_cmp_ne((uint32_t)st, F_NOENT);
                }
                uint64_t put = 1u;
                t_live_set(rec, c, put, live);
            }
            return;
        }
    }
#ifdef T_LME
    if (g_lme_img) t_setup_rec(local * g_f.S + q, rec);
#endif
    if (g_setup_stamp) {
        if (!F_OUTSIDE(&g_setup_stamp[(uint64_t)local * g_f.S + q], 8u)) HD_FATAL("h3u_setup_image");
        uint64_t st = g_setup_stamp[(uint64_t)local * g_f.S + q];
        a_stamp(st);
        uint32_t tomb = 0;
        memcpy(rec + 8, &st, 8); memcpy(rec + 16, &tomb, 4);
    }
}
int ecall_f_coh(uint32_t i, uint32_t width, uint32_t members, uint32_t list_blk, uint32_t list_len, uint32_t active) {
    FSetupG sg_(1u << L_INIT); if (!sg_.ok) return 9;    /* setup only */
    AControl ac; if (!ac.ok) return 9;
    a_cohort(i,width,members,list_blk,list_len,active);
    if (i >= g_f.ncoh || active > members) return 1;
    g_coh[i].width = width; g_coh[i].members = members; g_coh[i].list_blk = list_blk; g_coh[i].list_len = list_len; g_coh[i].npend = 0;
    g_coh[i].active = active;                            /* members with records */
    return 0;
}
int ecall_f_win(uint32_t ent, uint32_t size, uint32_t cohort, uint32_t last) {
    FSetupG sg_(1u << L_INIT); if (!sg_.ok) return 9;
    AControl ac; if (!ac.ok) return 9;
    /* the slot is taken by one compare-and-swap that also checks the bound, so two callers never pass the last slot */
    uint32_t v = __atomic_load_n(&g_f.wl, __ATOMIC_SEQ_CST);
    F_HOOK(20);
    do { if (v >= F_WMAX) return 1; } while (!__atomic_compare_exchange_n(&g_f.wl, &v, v + 1u, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    FWin &w = g_win[v];
    a_window(ent,size,cohort,last);
    w.key = 0; w.ent = ent; w.size = size; w.cohort = cohort; w.last = last; w.seq = 0; w.kind = 0;
    return 0;
}
static void f_lanes(uint32_t occ, uint32_t bank);
/* R as of the state file: occupied slots first, with their records sealed from a stamp. Then every lane. */
int ecall_f_r(uint32_t slot, uint32_t ent, uint32_t q, uint32_t cohort, uint32_t p) {
    FSetupG sg_(1u << L_INIT); if (!sg_.ok) return 9;
    AControl ac; if (!ac.ok) return 9;
    a_row(slot,ent,q,cohort,p);
    if (slot >= g_f.F) return 1;
    FTag &t = g_tag[slot];
    t.key = ((uint64_t)ent << 32) | q; t.cohort = cohort; t.p = p; t.slot = slot; t.fl = FL_OCC; t.mv = 0;
    uint8_t rec[F_REC];
    f_fill(rec, ((uint64_t)ent << 32) ^ q);
    uint32_t tomb = 0;
    memcpy(rec + 8, &ent, 4); memcpy(rec + 12, &q, 4); memcpy(rec + 16, &tomb, 4);
#ifdef T_LME
    t_lme_r_rec(ent, q, rec);                           /* a LongMemEval R record carries its real vector and code */
#endif
    f_rec_write(slot, rec);
    f_pay_write(t.pid, 1u, rec);
    return 0;
}
/* the end of setup. The lifecycle goes to closing only if no setup step is inside, and to running once the lanes are built; setup
 * ecalls refuse from then on, and the host's setup images are no longer read. */
int ecall_f_r_done(void) {
    FClaim lc(&g_lifeclaim); if (!lc.ok) return 1;
    AControl ac; if (!ac.ok) return 9;
    uint32_t e = L_INIT;
    if (!__atomic_compare_exchange_n(&g_life, &e, (uint32_t)L_CLOSING, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return 1;
    if (__atomic_load_n(&g_setin, __ATOMIC_SEQ_CST)) { __atomic_store_n(&g_life, L_INIT, __ATOMIC_SEQ_CST); return 1; }
    a_complete();
    if (!f_banks_ready()) HD_FATAL("setup_a_banks");   /* both chunk banks, of one geometry */
#ifdef T_LME
    if (__atomic_load_n(&g_lme_code_bad, __ATOMIC_RELAXED)) HD_FATAL("h3x_lme_code");
#endif
    uint8_t rec[F_REC]; memset(rec, 0, F_REC);
    for (uint32_t s = 0; s < g_f.F; s++) if (!(g_tag[s].fl & FL_OCC)) f_rec_write(s, rec);
    uint32_t occ = 0;
    for (uint32_t s = 0; s < g_f.F; s++) occ += g_tag[s].fl & FL_OCC;
    f_lanes(occ, g_rbank);                               /* setup writes the live bank, with no query possible and no yield */
#ifndef F_NATIVE
    g_t.cstamp = nullptr; g_setup_dir = nullptr; g_setup_list = nullptr; g_setup_stamp = nullptr;   /* the native stand-in loads blocks lazily */
#endif
    __atomic_store_n(&g_life, L_RUN, __ATOMIC_SEQ_CST);
    return 0;
}

static uint32_t g_del_slot, g_del_pid;
/* ---- the update ---- */
/* Directory step, on one thread. kind 0 insert: ent gets a new q; kind 1 delete of (ent, q). Writes the entry's size back in *out_q. */
int ecall_f_u_dir(uint32_t kind, uint32_t ent, uint32_t qd, uint64_t seed, uint32_t *out_q) {
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    F_REQ(g_f.uph == UP_IDLE && !g_f.inb && kind <= 1u && g_f.pos < ((uint64_t)g_f.boundaries + 1u) * g_f.N && !__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST));
    F_REQ(ent < g_f.nU);                                 /* an entity outside the directory is refused before any access */
    F_REQ(!out_q || F_OUTSIDE(out_q, 4u));
    if (!f_m_enter()) return F_EPHASE;
    F_HOOK(6);
    F_HOOK(15);                                          /* a host may hold the directory step here, inside the exclusion */
    F_ADMIT(1, kind, ent);
    FDirCtx x; memset(&x, 0, sizeof(x));
    x.op = kind == 0 ? OP_INSERT : OP_READ;
    FDirE o = f_dir(ent, x);
    uint32_t q = o.size;                                 /* insert: the next slot of the run */
    hd_cmov_u32(hd_cmp_ne(kind, 0), &q, qd);
    uint64_t valid = hd_cmp_a(o.size + (kind == 0 ? 1u : 0u), q);
    uint64_t in_run = hd_cmp_a(o.p, q) & valid;
    uint32_t target = o.start;
    hd_cmov_u32(in_run, &target, o.start + q);
    g_u.target = target; g_u.in_run = in_run; g_u.ent = ent; g_u.q = q; g_u.kind = kind; g_u.cohort = o.cohort;
    g_u.size = o.size + (kind == 0 ? 1u : 0u); g_u.p = o.p;
    uint32_t tomb = kind == 0 ? 0u : F_TOMBMARK;
    if (kind == 0) f_fill(g_u.rec, seed);
    else {  /* kind is public; every update encodes, tombstone bodies stay zero */
        memset(g_u.rec, 0, F_REC);
        rec_seal_code(g_u.rec);
        memset(g_u.rec + F_COFF, 0, F_PQ_BYTES);
    }
    memcpy(g_u.rec + 8, &ent, 4); memcpy(g_u.rec + 12, &q, 4); memcpy(g_u.rec + 16, &tomb, 4);
    /* record q of a run sits on shard (start + q) mod S as that shard's record u = q div S, whose code is slot u mod 36 of the shard's
     * code block u div 36, at start + S cm + (q mod S) + S (u div 36). Real only in a run with codes; a delete writes the tombstone's code. */
    {
        uint32_t S = g_f.S, d = mod_s(q, S), u = div_s(q, S), cm = t_cm_s(o.p);
        uint64_t has = hd_cmp_a(cm, g_t.rr);
        g_u.ctarget = o.start + S * cm + d + S * (u / T_CPB);
        g_u.cslot = u % T_CPB;
        g_u.cin = in_run & has;
        hd_cmov_u32(g_u.cin ^ 1u, &g_u.ctarget, o.start);   /* a write that keeps nothing goes to the run's own first block */
        t_code_of(g_u.rec, g_u.code);
    }
    if (out_q) *out_q = q;
    /* the shard masks are cleared before the phase is published, so no shard can finish into a mask that is cleared after it */
    /* and the masks carry this update's number, so a part that read its phase in an earlier update cannot claim in this one */
    __atomic_store_n(&g_f.umask, f_opw(g_f.pos), __ATOMIC_SEQ_CST); __atomic_store_n(&g_f.udone, f_opw(g_f.pos), __ATOMIC_SEQ_CST);
    F_HOOK(8);
    __atomic_store_n(&g_f.uph, (uint32_t)UP_DIR, __ATOMIC_RELEASE);
    f_m_exit();
    return 0;
}
/* Shard q's part of the one-block write: every shard makes the access; the one holding the target writes, if it is in the run. */
int ecall_f_u_oram(uint32_t q) {
    uint64_t op = __atomic_load_n(&g_f.pos, __ATOMIC_SEQ_CST);   /* the update this part belongs to, read before its phase */
    F_REQ(__atomic_load_n(&g_f.uph, __ATOMIC_ACQUIRE) == UP_DIR && q < g_f.S);
    F_HOOK(19);                                          /* a host may hold the part here, between its check and its claim */
    if (!f_once_op(&g_f.umask, op, q)) return F_EPHASE;
    FDone dn(&g_f.udone, q);
    F_ADMIT(2, q, 0);
    F_HOOK(3);
    f_write_one(q, g_u.target, g_u.in_run, g_u.rec);
    t_code_one(q, g_u.ctarget, g_u.cin, g_u.cslot, g_u.code);   /* every shard, every update */
    return 0;
}
/* One write to R's payload ORAM on every update, real or dummy: an insert writes its slot's free id if the record went to R; a delete
 * writes a tombstone to the id of the row it hit, if any. Both ids come from enclave memory at public positions or by a full pass. */
int ecall_f_u_pay(void) {
    uint64_t in;
    uint32_t pid;
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    F_REQ(g_u.kind == 0 ? g_f.uph == UP_DIR && f_all_op(&F_UDONE, g_f.pos) : g_f.uph == UP_TAGS);
    F_ADMIT(3, g_u.kind, 0);
    if (g_u.kind == 0) { pid = g_tag[g_f.C + (uint32_t)(g_f.pos % g_f.N)].pid; in = hd_cmp_eq(g_u.in_run, 0); }
    else { pid = g_del_pid; in = hd_cmp_ne(g_del_slot, F_NOENT); }
    f_pay_write(pid, in, g_u.rec);
    uint32_t next = g_u.kind == 0 ? UP_PAY : UP_DPAY;
    /* as the directory step; and only a delete clears the delete masks, so a delete pass held across an insert stays refused */
    if (next == UP_DPAY) { __atomic_store_n(&g_f.dmask, f_opw(g_f.pos), __ATOMIC_SEQ_CST); __atomic_store_n(&g_f.ddone, f_opw(g_f.pos), __ATOMIC_SEQ_CST); }
    F_HOOK(14);
    __atomic_store_n(&g_f.uph, next, __ATOMIC_RELEASE);
    return 0;
}
/* R's next slot and the buffer row, for an insert. */
static void f_row(void) {
    FRowB b; memset(&b, 0, sizeof(b));
    b.ent = g_u.ent; b.cohort = g_u.cohort; b.size = g_u.size; b.kind = g_u.kind; b.seq = g_f.pos;
    uint32_t i = (uint32_t)(g_f.pos % g_f.N);
    F_TR(0xE002u, i, 1);
    if (g_bv[i] == UINT32_MAX) HD_FATAL("h3v_row_version");       /* as R's slots */
    g_bv[i]++;
    if (f_seal_rec(0x5e3bd000u, i, g_bv[i], (const uint8_t *)&b, (uint32_t)sizeof(b), g_h_rows + (uint64_t)i * (sizeof(b) + 16u))) HD_FATAL("h3f_row_seal");
    g_f.pos++;
}
int ecall_f_u_r(void) {
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    F_REQ(g_f.uph == UP_PAY);
    F_ADMIT(4, 0, 0);
    uint32_t i = (uint32_t)(g_f.pos % g_f.N), slot = g_f.C + i;
    uint64_t in_r = hd_cmp_eq(g_u.in_run, 0);
    /* The tag, at its public position. */
    FTag &t = g_tag[slot];
    uint64_t key = UINT64_MAX; uint32_t fl = 0;
    hd_cmov_u64(in_r, &key, ((uint64_t)g_u.ent << 32) | g_u.q);
    hd_cmov_u32(in_r, &fl, FL_OCC);
    t.key = key; t.fl = fl; t.cohort = g_u.cohort; t.p = g_u.p; t.slot = slot; t.mv = 0;
    /* The slot's full record: a zero record when it went to the run. */
    uint8_t rec[F_REC]; memset(rec, 0, F_REC);
    hd_cmov_buf(in_r, rec, g_u.rec, F_REC);
    f_rec_write(slot, rec);
    f_lane_write(slot, rec, g_u.ent, in_r);
    f_row();
    __atomic_store_n(&g_f.uph, (uint32_t)UP_IDLE, __ATOMIC_RELEASE);
    return 0;
}
/* A delete: the tag pass, then worker t's share of the pass over R's chunks, then the buffer row. */
int ecall_f_del_tags(void) {
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    F_REQ(g_f.uph == UP_DIR && g_u.kind == 1u && f_all_op(&F_UDONE, g_f.pos));
    F_ADMIT(5, 0, 0);
    uint64_t key = ((uint64_t)g_u.ent << 32) | g_u.q;
    uint32_t hit = F_NOENT, pid = g_tag[0].pid;
    for (uint32_t s = 0; s < g_f.F; s++) {
        uint64_t m = hd_cmp_eq(g_tag[s].key, key);
        uint32_t fl = g_tag[s].fl;
        hd_cmov_u32(m, &fl, fl | FL_TOMB);
        g_tag[s].fl = fl;
        hd_cmov_u32(m, &hit, s);
        hd_cmov_u32(m, &pid, g_tag[s].pid);
    }
    g_del_slot = hit; g_del_pid = pid;
    __atomic_store_n(&g_f.uph, (uint32_t)UP_TAGS, __ATOMIC_RELEASE);
    return 0;
}
int ecall_f_del_pass(uint32_t t, uint32_t T) {
    uint64_t op = __atomic_load_n(&g_f.pos, __ATOMIC_SEQ_CST);   /* the delete this pass belongs to */
    F_REQ(__atomic_load_n(&g_f.uph, __ATOMIC_ACQUIRE) == UP_DPAY && T == g_f.S && t < T);
    F_HOOK(16);                                          /* a host may hold the pass here, between its check and its claim */
    if (!f_once_op(&g_f.dmask, op, t)) return F_EPHASE;
    FDone dn(&g_f.ddone, t);
    F_ADMIT(6, t, 0);
    return f_del_chunks(t, T, g_del_slot);
}
int ecall_f_del_row(void) {
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    F_REQ(g_f.uph == UP_DPAY && f_all_op(&F_DDONE, g_f.pos));
    F_ADMIT(7, 0, 0);
    f_row();
    __atomic_store_n(&g_f.uph, (uint32_t)UP_IDLE, __ATOMIC_RELEASE);
    return 0;
}

/* ---- the boundary: selection ---- */
static inline uint64_t f_winkey1(uint32_t ent, uint32_t seq) { return ((uint64_t)ent << 32) | seq; }
static inline uint64_t f_winkey2(uint32_t coh, uint32_t size, uint32_t ent) {
    return ((uint64_t)coh << 44) | ((uint64_t)(0xFFFFFu - size) << 24) | ent;
}
/* an insert row whose size is 1 is its entity's first record; its cohort, the entity's since no boundary has run since, gains
 * a member with records. A function of D, as the rest of selection. */
static inline void f_raise(const FRowB &b) {
    if (b.kind == 0u && b.size == 1u) {
        if (b.cohort >= g_f.ncoh) HD_FATAL("h3v_row_cohort");
        g_coh[b.cohort].active++;
    }
}
/* Under lockstep, which keeps no window list, the epoch's rows are read for the raise alone. */
static void f_raise_rows(void) {
    uint8_t raw[sizeof(FRowB)];
    for (uint32_t i = 0; i < g_f.N; i++) {
        F_TR(0xE002u, i, 0);
        if (f_open_rec(0x5e3bd000u, i, g_bv[i], g_h_rows + (uint64_t)i * (sizeof(FRowB) + 16u), (uint32_t)sizeof(FRowB), raw)) HD_FATAL("h3f_row_auth");
        FRowB b; memcpy(&b, raw, sizeof(b));
        f_raise(b);
    }
}
/* The window list's two sorts: the carried list, the N new rows on a boundary's first pass, and the moved table. */
static void f_window(uint32_t first_pass) {
    uint32_t n = g_f.wl;
    if ((uint64_t)n + (first_pass ? g_f.N : 0u) + g_f.nmoved > F_WMAX) HD_FATAL("h3f_window_full");
    FPH(PH_WSORT);
    if (first_pass) {
        uint8_t raw[sizeof(FRowB)];
        for (uint32_t i = 0; i < g_f.N; i++) {
            F_TR(0xE002u, i, 0);
            if (f_open_rec(0x5e3bd000u, i, g_bv[i], g_h_rows + (uint64_t)i * (sizeof(FRowB) + 16u), (uint32_t)sizeof(FRowB), raw)) HD_FATAL("h3f_row_auth");
            FRowB b; memcpy(&b, raw, sizeof(b));
            f_raise(b);
            FWin &w = g_win[n++];
            w.ent = b.ent; w.size = b.size; w.cohort = b.cohort; w.last = g_f.k; w.seq = 1u + i; w.kind = 1;
        }
    }
    for (uint32_t i = 0; i < g_f.nmoved; i++) {
        FWin &w = g_win[n++];
        w.ent = g_moved[i].ent; w.size = 0; w.cohort = g_moved[i].cohort; w.last = 0; w.seq = 0x80000000u + i; w.kind = 2;
    }
    g_f.nmoved = 0;
    for (uint32_t i = 0; i < n; i++) g_win[i].key = f_winkey1(g_win[i].ent, g_win[i].seq);
    f_sort32(g_win, n, 1u);
    /* One pass: a row inherits from the entity's row before it, and that row is dropped. A moved row sets the cohort of a
     * listed entity and neither ages nor adds it. */
    uint64_t DROP = 1ull << 63;
    uint32_t T = F_T;
    uint32_t kept = 0;
    for (uint32_t i = 0; i < n; i++) {
        FWin &w = g_win[i];
        uint64_t same = i ? hd_cmp_eq(g_win[i - 1].ent, w.ent) : 0;
        uint64_t moved = hd_cmp_eq(w.kind, 2u);
        uint32_t size = w.size, cohort = w.cohort, last = w.last, kind = w.kind;
        if (i) {
            hd_cmov_u32(same & moved, &size, g_win[i - 1].size);
            hd_cmov_u32(same & moved, &last, g_win[i - 1].last);
            hd_cmov_u32(same & moved, &kind, g_win[i - 1].kind);
        }
        w.size = size; w.cohort = cohort; w.last = last; w.kind = kind;
        if (size > 0xFFFFFu) HD_FATAL("h3f_size_field");
    }
    /* Second pass: rows whose entity ended here are kept unless moved-only or past the window. */
    for (uint32_t i = 0; i < n; i++) {
        FWin &w = g_win[i];
        uint64_t last_of_ent = (i + 1 < n) ? hd_cmp_ne(g_win[i + 1].ent, w.ent) : 1u;
        uint64_t listed = hd_cmp_ne(w.kind, 2u);
        uint64_t young = hd_cmp_a(T, g_f.k - w.last);
        uint64_t keep = last_of_ent & listed & young;
        uint64_t key = f_winkey2(w.cohort, w.size, w.ent);
        hd_cmov_u64(keep ^ 1u, &key, DROP | w.ent);
        w.key = key;
        kept += (uint32_t)keep;
    }
    f_sort32(g_win, n, 1u);
    for (uint32_t i = 0; i < kept; i++) { g_win[i].kind = 0; g_win[i].seq = 0; }
    g_f.wl = kept;
    FPH(PH_SELECT);
}

static uint32_t f_lower(uint64_t key, uint32_t n) {     /* first window row with key at or above key: plain, a function of D */
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t m = (lo + hi) / 2; if (g_win[m].key < key) lo = m + 1; else hi = m; }
    return lo;
}
static uint32_t g_order[F_CMAX];
static void f_new_move(uint32_t pe, uint32_t w1, uint32_t cohort, uint32_t catchup) {
    if (g_f.nmoves >= F_MVMAX) HD_FATAL("h3f_moves_full");
    uint32_t i = g_f.nmoves++;
    FMove &m = g_mv[i]; FPe &e = g_pe[pe];
    memset(&m, 0, sizeof(m));
    m.ent = e.ent; m.p0 = e.p; m.w1 = w1; m.cohort = cohort; m.pe = pe; m.next = F_NOENT; m.catchup = catchup; m.size = e.size;
    if (e.mv_tail == F_NOENT) e.mv_head = i; else g_mv[e.mv_tail].next = i;
    e.mv_tail = i;
}
static inline void f_moved(uint32_t ent, uint32_t cohort) {
    if (g_f.lockstep) return;                            /* no window list to tell */
    if (g_f.nmoved >= F_MVMAX) HD_FATAL("h3f_moved_full");
    g_moved[g_f.nmoved].ent = ent; g_moved[g_f.nmoved].cohort = cohort; g_f.nmoved++;
}
static void f_list_write(uint32_t coh, uint32_t n) {     /* the group, sorted, in new list blocks */
    std::sort(g_group, g_group + n);
    uint32_t blk = g_f.list_next, nb = (n + F_LISTPER - 1u) / F_LISTPER;
    if (blk + nb > g_f.list_blocks) HD_FATAL("h3f_list_space");
    uint32_t buf[F_LISTPER];
    for (uint32_t b = 0; b < nb; b++) {
        memset(buf, 0xff, sizeof(buf));
        uint32_t c = n - b * F_LISTPER; if (c > F_LISTPER) c = F_LISTPER;   /* clamp-ok: the last block of a list holds the rest */
        memcpy(buf, g_group + b * F_LISTPER, c * 4u);
        FListCtx lc = {buf, NULL};
        g_f.listops++;
        f_block(g_f.list_lo + blk + b, f_list_fn, &lc); f_yield();
    }
    g_f.list_next = blk + nb;
    g_coh[coh].list_blk = blk; g_coh[coh].list_len = n;
}

/* empty members popped from cohort coh's list go back to its front, in pop order, ahead of the entries not yet popped, as
 * the simulator's st[0:0] = aside. The list is written again in fresh blocks; only boundaries that popped an empty member pay this. */
static uint32_t g_z[1u << 16];
/* Streamed: the new list is z then the old entries, built one block at a time; old block ob is read when the first entry from it is
 * needed, so each old block is read once and no copy of the list is made. */
static void f_list_prepend(uint32_t coh, const uint32_t *z, uint32_t nz) {
    FCoh &c = g_coh[coh];
    uint32_t len = c.list_len, n = nz + len;
    uint32_t blk = g_f.list_next, nb = (n + F_LISTPER - 1u) / F_LISTPER;
    if (blk + nb > g_f.list_blocks) HD_FATAL("h3f_list_space");
    uint32_t ibuf[F_LISTPER], obuf[F_LISTPER], loaded = F_NOENT;
    for (uint32_t b = 0; b < nb; b++) {
        memset(obuf, 0xff, sizeof(obuf));
        uint32_t cnt = n - b * F_LISTPER; if (cnt > F_LISTPER) cnt = F_LISTPER;   /* clamp-ok: the last block of a list holds the rest */
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t p = b * F_LISTPER + i;
            if (p < nz) { obuf[i] = z[p]; continue; }
            uint32_t q = p - nz, ob = q / F_LISTPER;
            if (ob != loaded) {
                FListCtx lc = {NULL, ibuf};
                g_f.listops++;
                f_block(g_f.list_lo + c.list_blk + ob, f_list_fn, &lc); f_yield();
                loaded = ob;
            }
            obuf[i] = ibuf[q % F_LISTPER];
        }
        FListCtx lc = {obuf, NULL};
        g_f.listops++;
        f_block(g_f.list_lo + blk + b, f_list_fn, &lc); f_yield();
    }
    g_f.list_next = blk + nb;
    c.list_blk = blk; c.list_len = n;
}

/* One cohort's visit in one pass. Returns 1 if a group moved. */
static uint32_t f_visit(uint32_t g) {
    FCoh &c = g_coh[g];
    uint32_t nP = c.npend, alpha = g_f.alpha, m = c.members, rest = m - nP, kind, whole, need = 0;
    /* only members with records count toward alpha; every pending member has records */
    if (c.active < nP || c.active > m) HD_FATAL("h3v_active_count");
    uint32_t rest_n = c.active - nP;
    if (nP >= alpha * g_f.split && (rest == 0 || rest_n >= alpha)) { kind = 0; whole = rest == 0; }
    else if (nP >= alpha && rest_n < alpha) { kind = 1; whole = 1; }
    else if (g_f.region > (int64_t)g_f.C) {
        need = nP < alpha ? alpha - nP : 0;
        kind = 2; whole = (int64_t)rest_n - (int64_t)need < (int64_t)alpha;
    } else return 0;
    if (g_f.lockstep) whole = 1;                         /* policy switch: a fixed cluster never splits (ShieldDB's rule, trial 7) */
    uint32_t w = c.width, ti = f_top_idx(w), new_w;
    if (ti + 1u < g_f.ntops) new_w = g_f.tops[ti + 1u];
    else { new_w = 2u * w; if (g_f.ntops >= F_MAXTOPS) HD_FATAL("h3f_tops"); g_f.tops[g_f.ntops++] = new_w; }
    uint32_t dest = g;
    if (!whole) {
        if (g_f.ncoh >= F_CMAX) HD_FATAL("h3f_cohorts_full");
        dest = g_f.ncoh++;
        g_coh[dest].width = new_w; g_coh[dest].members = 0; g_coh[dest].npend = 0; g_coh[dest].list_len = 0; g_coh[dest].active = 0;
    }
    uint32_t nx = 0, ny = 0, ns = 0, stale = 0, ng = 0, nd = 0, na = nP, nz = 0;   /* na, members with records in the group; nz, empty pops */
    /* Companions, unless the whole cohort moves. */
    if (kind == 2 && !whole) {
        uint32_t i = f_lower(((uint64_t)g << 44), g_f.wl);
        for (; i < g_f.wl && nx < need && g_win[i].cohort == g; i++) {
            if (g_win[i].size > w) continue;             /* pending */
            if (g_win[i].size == 0u) continue;           /* a companion has records */
            FDirCtx x; memset(&x, 0, sizeof(x));
            x.op = OP_SET; x.g = g; x.dest = dest; x.w = new_w;
            f_dir(g_win[i].ent, x);
            if (!x.good) HD_FATAL("h3f_window_stale");
            na += x.old.size > 0u;
            g_x[nx++] = g_win[i].ent;
            g_group[ng++] = g_win[i].ent; nd++;
            f_moved(g_win[i].ent, dest);
        }
        uint32_t lbuf[F_LISTPER], loaded = F_NOENT;
        while (nx + ny < need) {
            if (!c.list_len) HD_FATAL("h3f_list_empty");
            uint32_t idx = c.list_len - 1u, b = c.list_blk + idx / F_LISTPER;
            if (b != loaded) { FListCtx lc = {NULL, lbuf}; g_f.listops++; f_block(g_f.list_lo + b, f_list_fn, &lc); f_yield(); loaded = b; }
            uint32_t e = lbuf[idx % F_LISTPER];
            c.list_len = idx;
            FDirCtx x; memset(&x, 0, sizeof(x));
            x.op = OP_POP; x.g = g; x.dest = dest; x.w = new_w;
            for (uint32_t t = 0; t < nx; t++) x.taken |= g_x[t] == e;
            f_dir(e, x);
            if (x.good) { g_y[ny++] = e; g_group[ng++] = e; nd++; f_moved(e, dest); na += x.old.size > 0u; }
            else if (x.old.cohort == g && x.old.size == 0u) {   /* an empty member, put back at the list's front below */
                if (nz >= (1u << 16)) HD_FATAL("h3v_aside_full");
                g_z[nz++] = e;
            }
            else { if (ns < (1u << 16)) g_s[ns] = e; ns++; }
        }
        if (nz) f_list_prepend(g, g_z, nz);
    }
    /* Pending entities: a move each, its directory access made when it runs. */
    uint32_t o0 = c.ostart;
    for (uint32_t i = o0; i < o0 + nP; i++) {
        FPe &e = g_pe[g_ord[i]];
        f_new_move(g_ord[i], new_w, dest, 0);
        { FDirCtx x; memset(&x, 0, sizeof(x)); x.op = OP_MOVE; x.mv = g_f.nmoves - 1u; f_dir(e.ent, x); }   /* a later pass sees the new cohort */
        if (e.p < w) g_f.region -= (int64_t)(w - e.p);
        if (e.size > w) g_f.region -= (int64_t)((e.size < new_w ? e.size : new_w) - w);
        e.p = new_w; e.cohort = dest;
        g_group[ng++] = e.ent;
        f_moved(e.ent, dest);
    }
    /* A whole cohort walks its list. */
    if (whole) {
        uint32_t lbuf[F_LISTPER], blk = c.list_blk, len = c.list_len, nb = (len + F_LISTPER - 1u) / F_LISTPER;
        for (uint32_t b = nb; b-- > 0;) {
            FListCtx lc = {NULL, lbuf};
            g_f.listops++;
            f_block(g_f.list_lo + blk + b, f_list_fn, &lc); f_yield();
            uint32_t cnt = (b + 1u == nb) ? len - b * F_LISTPER : F_LISTPER;
            for (uint32_t j = cnt; j-- > 0;) {
                uint32_t e = lbuf[j], lo = o0, hi = o0 + nP;
                while (lo < hi) { uint32_t mid = (lo + hi) / 2; if (g_pe[g_ord[mid]].ent < e) lo = mid + 1; else hi = mid; }
                if (lo < o0 + nP && g_pe[g_ord[lo]].ent == e) continue;   /* pending here: its move rewrites it */
                FDirCtx x; memset(&x, 0, sizeof(x));
                x.op = OP_SET; x.g = g; x.dest = dest; x.w = new_w;
                f_dir(e, x);
                if (x.good) { g_group[ng++] = e; nd++; f_moved(e, dest); na += x.old.size > 0u; } else stale++;
            }
        }
        if (nd != rest) { F_DBG("walk g=%u nd=%u rest=%u len=%u nP=%u members=%u kind=%u stale=%u\n", g, nd, rest, len, nP, m, kind, stale); F_WALKFATAL; }
    }
    /* The group's list. A whole cohort's new list replaces the old. */
    uint32_t total = ng;
    c.members -= total;
    g_coh[dest].members += total;
    c.active -= na;                                      /* the count moves with its members */
    g_coh[dest].active += na;
    g_coh[dest].width = new_w;
    FPH(PH_LISTS);
#ifdef F_EVENTS
    FEV('G', g, dest, kind, w, new_w, nP, rest, (uint32_t)g_f.region);
    FEV('N', rest_n, 0, 0, 0, 0, 0, 0, 0);               /* the remainder that counted toward alpha */
    for (uint32_t i = 0; i < nx; i++) FEV('X', g_x[i], 0, 0, 0, 0, 0, 0, 0);
    for (uint32_t i = 0; i < ny; i++) FEV('Y', g_y[i], 0, 0, 0, 0, 0, 0, 0);
    for (uint32_t i = 0; i < ns; i++) FEV('S', g_s[i], 0, 0, 0, 0, 0, 0, 0);
    for (uint32_t i = 0; i < nz; i++) FEV('Z', g_z[i], 0, 0, 0, 0, 0, 0, 0);
    FEV('W', stale, 0, 0, 0, 0, 0, 0, 0);
    for (uint32_t i = o0; i < o0 + nP; i++) { FMove &mm = g_mv[g_pe[g_ord[i]].mv_tail]; FEV('M', mm.ent, mm.p0, new_w, 0, 0, 0, 0, 0); }
#endif
    if (g_f.lockstep) std::sort(g_group, g_group + total);   /* its list never changes */
    else f_list_write(dest, total);
#ifdef F_EVENTS
    { uint32_t oi = o0;                                  /* non-pending members, ascending: the sorted group less the pending */
      for (uint32_t i = 0; i < total; i++) {
          while (oi < o0 + nP && g_pe[g_ord[oi]].ent < g_group[i]) oi++;
          if (oi < o0 + nP && g_pe[g_ord[oi]].ent == g_group[i]) continue;
          FEV('D', g_group[i], 0, 0, 0, 0, 0, 0, 0);
      } }
#endif
    g_f.stale_total += ns + stale;
    FPH(PH_SELECT);
    return 1;
}

static bool f_order_lt(uint32_t a, uint32_t b) {
    if (g_coh[a].npend != g_coh[b].npend) return g_coh[a].npend > g_coh[b].npend;
    return a < b;
}
static bool f_pe_lt(uint32_t a, uint32_t b) {
    return g_pe[a].cohort != g_pe[b].cohort ? g_pe[a].cohort < g_pe[b].cohort : g_pe[a].ent < g_pe[b].ent;
}

/* Everything up to the moves' data: selection makes every directory access, a move's included, so that a repeated pass reads
 * current entries. Returns the number of batches; the moves' data accesses follow by ecall. */
int ecall_f_b_select(void) {
    FClaim cl(&g_f.sclaim); F_REQN(cl.ok);
    F_REQN(g_f.uph == UP_IDLE && !g_f.inb && g_f.pos == ((uint64_t)g_f.boundaries + 1u) * g_f.N);
    if (!f_m_enter()) return -(int)F_EPHASE;
    F_ADMIT(8, 0, 0);
    F_HOOK(5);
    g_old_n = 0; g_f.in_sel = 1;
    g_f.inb = 1; g_f.bnext = 0; g_f.bmi = 0; g_f.bend = 0; g_f.mmask = 0;
    uint32_t F = g_f.F;
    g_f.nmoves = 0; g_f.npe = 0; g_f.dirops = 0; g_f.listops = 0; g_f.passes_b = 0;
    FPH(PH_TAGSORT);
    f_sort32(g_tag, F, 1u);
    FPH(PH_PENDING);
    /* R's tags, by (entity, q): an entity's last row names its size, cohort and run. */
    int64_t region = 0;
    for (uint32_t i = 0; i < F; i++) {
        if (g_tag[i].key == UINT64_MAX) continue;
        region++;
        uint32_t ent = (uint32_t)(g_tag[i].key >> 32), q = (uint32_t)g_tag[i].key;
        if (g_f.npe == 0 || g_pe[g_f.npe - 1].ent != ent) {
            FPe &n = g_pe[g_f.npe++];
            n.ent = ent; n.mv_head = n.mv_tail = F_NOENT; n.cohort = g_tag[i].cohort; n.p = g_tag[i].p; n.in_pass = 0;
        }
        FPe &e = g_pe[g_f.npe - 1];
        e.size = q + 1u; e.cohort = g_tag[i].cohort; e.p = g_tag[i].p;
    }
    g_f.region = region;
    FEV('B', g_f.k, (uint32_t)region, 0, 0, 0, 0, 0, 0);
    /* Catch-ups first: a run enlarged to the entity's width. */
    FPH(PH_CATCH);
    for (uint32_t i = 0; i < g_f.npe; i++) {
        FPe &e = g_pe[i];
        uint32_t w = g_coh[e.cohort].width;
        if (e.p < w) {
            FEV('C', e.ent, e.p, w, 0, 0, 0, 0, 0);
            g_f.region -= (int64_t)((e.size < w ? e.size : w) - e.p);
            f_new_move(i, w, e.cohort, 1);
            { FDirCtx x; memset(&x, 0, sizeof(x)); x.op = OP_MOVE; x.mv = g_f.nmoves - 1u; f_dir(e.ent, x); }
            e.p = w;
        }
    }
    FEV('A', (uint32_t)g_f.region, 0, 0, 0, 0, 0, 0, 0);
    uint32_t pass = 0;
    for (;;) {
        FEV('P', pass, 0, 0, 0, 0, 0, 0, 0);
        g_f.passes_b++;
        if (!g_f.lockstep) f_window(pass == 0);
        else if (pass == 0) f_raise_rows();
        pass++;
        /* The cohort counters: one pass over the table, padded to its capacity. */
        FPH(PH_COUNTERS);
        for (uint32_t c = 0; c < F_CMAX; c++) g_coh[c].npend = 0;
        uint32_t no = 0;
        for (uint32_t i = 0; i < g_f.npe; i++) {
            FPe &e = g_pe[i];
            if (e.size > g_coh[e.cohort].width) { g_ord[no++] = i; g_coh[e.cohort].npend++; }
        }
        std::sort(g_ord, g_ord + no, f_pe_lt);
        uint32_t nc = 0;
        for (uint32_t i = 0; i < no; i++) {
            uint32_t c = g_pe[g_ord[i]].cohort;
            if (i == 0 || g_pe[g_ord[i - 1]].cohort != c) { g_coh[c].ostart = i; g_order[nc++] = c; }
        }
        std::sort(g_order, g_order + nc, f_order_lt);
        FPH(PH_SELECT);
        uint32_t moved_any = 0;
        for (uint32_t i = 0; i < nc; i++) moved_any |= f_visit(g_order[i]);
        if (!moved_any || g_f.region <= (int64_t)g_f.C) break;
        g_f.passes_total++;
    }
    FEV('E', g_f.k, (uint32_t)g_f.region, pass, 0, 0, 0, 0, 0);
    if (g_f.region > (int64_t)g_f.C) HD_FATAL("h3f_R_above_C");
    /* Each tag's fate: it leaves for the first move whose new run holds q, or stays with its entity's final cohort and run. */
    FPH(PH_FATE);
    uint32_t pi = 0;
    for (uint32_t i = 0; i < F; i++) {
        FTag &t = g_tag[i];
        if (t.key == UINT64_MAX) continue;
        uint32_t ent = (uint32_t)(t.key >> 32), q = (uint32_t)t.key;
        while (g_pe[pi].ent != ent) pi++;
        FPe &e = g_pe[pi];
        if (q >= e.p) { t.cohort = e.cohort; t.p = e.p; continue; }
        uint32_t mi = e.mv_head;
        while (q >= g_mv[mi].w1) mi = g_mv[mi].next;
        t.fl |= FL_LEAVE; t.mv = mi;
        g_mv[mi].nrec++;
        if (g_mv[mi].nrec > g_f.nrec_max) g_f.nrec_max = g_mv[mi].nrec;
    }
    /* Stage offsets and batches, by the moves' order. */
    uint32_t off = 0, batch = 0;
    for (uint32_t i = 0; i < g_f.nmoves; i++) {
        FMove &m = g_mv[i];
        if (m.nrec > F_STAGE / 2u) HD_FATAL("h3f_stage_small");
        if (off + m.nrec > F_STAGE / 2u) { g_batch_end[batch++] = i; off = 0; if (batch >= 255u) HD_FATAL("h3f_batches"); }
        m.stage_off = off; m.batch = batch; off += m.nrec;
    }
    g_batch_end[batch++] = g_f.nmoves;
    g_f.nbatches = batch;
    for (uint32_t i = 0; i < F; i++) {
        FTag &t = g_tag[i];
        t.fl = (t.fl & 0xFFu) | (((t.fl & FL_LEAVE) ? g_mv[t.mv].batch : 0u) << 8);
        /* the slot sort's key, and the q that the extraction needs travels in the record's own stamp */
        t.key = t.slot;
    }
    /* Back to slot order. The first 32 bytes of each row hold no q now; the staged key comes from the record. */
    FPH(PH_TAGSORT);
    f_sort32(g_tag, F, 1u);
    FPH(PH_END);
    g_f.in_sel = 0;
    f_m_exit();
    return (int)g_f.nbatches;
}

/* Batch b's records into the stage: a fixed pass over all of R, windows of slots compacted against what is held, then the
 * records sorted by (move, q). Returns the first move past the batch. */
int ecall_f_b_stage(uint32_t b) {
    FClaim cl(&g_f.sclaim); F_REQN(cl.ok);
    F_REQN(g_f.inb && b == g_f.bnext && b < g_f.nbatches && g_f.bmi == (b ? g_batch_end[b - 1] : 0u));
    if (!f_m_enter()) return -(int)F_EPHASE;
    F_ADMIT(9, b, 0);
    F_HOOK(4);
    F_HOOK(7);                                           /* a host may hold the stage here, before its batch is extracted */
    uint32_t F = g_f.F, first = b ? g_batch_end[b - 1] : 0, end = g_batch_end[b], L = 0;
    for (uint32_t i = first; i < end; i++) L += g_mv[i].nrec;
    if (L) {
        FPH(PH_EXTRACT);
        uint32_t W = L < 1024u ? 1024u : L;
        if (L + W > F_STAGE) W = F_STAGE - L;
        if (W > F) W = F;                                 /* clamp-ok: an extraction window never wider than R; every slot is still read */
        uint32_t kept = 0;
        uint8_t rec[F_REC];
        for (uint32_t s0 = 0; s0 < F; s0 += W) {
            uint32_t n = s0 + W <= F ? W : F - s0;
            uint64_t acc = 0;
            for (uint32_t i = 0; i < L; i++) { g_stmk[i] = acc; acc += hd_cmp_a(kept, i); }
            for (uint32_t i = 0; i < n; i++) {
                const FTag &t = g_tag[s0 + i];
                f_rec_read(s0 + i, rec);
                uint32_t q; memcpy(&q, rec + 12, 4);
                uint64_t leave = hd_cmp_ne(t.fl & FL_LEAVE, 0) & hd_cmp_eq(t.fl >> 8, b);
                /* a tombstoned record enters its run as a tombstone */
                uint64_t tomb = hd_cmp_ne(t.fl & FL_TOMB, 0);
                uint8_t *st = F_ST(L + i);
                uint64_t key = ((uint64_t)t.mv << 32) | q;
                memcpy(st, &key, 8);
                memcpy(st + 8, rec, F_REC);
                { uint8_t z[F_REC]; memset(z, 0, F_REC); memcpy(z + 8, rec + 8, 8); uint32_t mk = F_TOMBMARK; memcpy(z + 16, &mk, 4);
                  hd_cmov_buf(tomb, st + 8, z, F_REC); }
                g_stmk[L + i] = acc; acc += leave;
            }
            g_stmk[L + n] = acc;
            FMem M = {&g_stage[0][0], sizeof(g_stage[0]), 0, g_stmk};
            f_mcompact(M, 0, L + n);
            kept = (uint32_t)acc;
        }
        if (kept != L) HD_FATAL("h3f_stage_count");
        FPH(PH_STAGESORT);
        f_st_sort(0, L, 1u);
        /* offsets become positions in this batch's sorted stage */
    }
    /* the batch is open to moves only now, with its records extracted and sorted; a move checks mi < bend */
    F_PT();
    g_f.bnext = b + 1u; g_f.mmask = 0;
    F_WORKDONE();                                        /* the search: the stage's work is done; what follows only publishes and leaves */
    F_PT();
    __atomic_store_n(&g_f.bend, end, __ATOMIC_RELEASE);
    F_PT();
    FPH(PH_END);
    f_m_exit();
    return (int)end;
}

/* After every shard has run: the old run's ids are free. with every shard's move claim held, so no move part sits between its
 * checks and its work while bmi and the shard mask change under it. */
int ecall_f_b_mdone(uint32_t mi) {
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    FAllShards ac(&g_f.mvclaim, f_allshards()); F_REQ(ac.ok);
    F_REQ(g_f.inb && mi == g_f.bmi && mi < __atomic_load_n(&g_f.bend, __ATOMIC_ACQUIRE) && __atomic_load_n(&g_f.mmask, __ATOMIC_ACQUIRE) == f_allshards());
    if (!f_m_enter()) return F_EPHASE;
    F_ADMIT(11, mi, 0);
    F_HOOK(1);
    f_free_run(g_mv[mi].so, g_mv[mi].p0);              /* runs are allocated only in selection, so an old run stays unused until the flip */
    g_f.bmi = mi + 1u;
    F_PT();
    g_f.mmask = 0;
    F_PT();
    f_m_exit();
    return 0;
}

/* Shard q's part of a move: reads the old run's ceil(p / S) blocks and writes the new run's ceil(w' / S), F_CH to a map lookup.
 * One ecall per F_CH, so that a query can run between them; returns F_MORE until the shard's part is done. */
#define F_MORE 2
struct FWrCtx { uint64_t in; const uint8_t *src; };
static uint32_t g_mlive[MAXS][F_CH];              /* carried beside each generated code, including tombstones */
static uint8_t g_mcode[MAXS][F_CH][T_CB];               /* the codes of a chunk's records, in its order */
int ecall_f_b_move(uint32_t q, uint32_t mi) {
    F_REQ(q < g_f.S);
    FShardClaim cl(&g_f.mvclaim, q); F_REQ(cl.ok);       /* one chunk of a shard at a time: progress is g_mu[q] */
    F_REQ(g_f.inb && mi == g_f.bmi && mi < __atomic_load_n(&g_f.bend, __ATOMIC_ACQUIRE));
    F_HOOK(13);                                          /* a host may hold a move part here, between its checks */
    if ((__atomic_load_n(&g_f.mmask, __ATOMIC_ACQUIRE) >> q) & 1u) return F_EPHASE;
    if (!f_m_enter()) return F_EPHASE;
    F_ADMIT(10, q, mi);
    const FMove &m = g_mv[mi];
    uint32_t S = g_f.S, cmo = (m.p0 + S - 1u) / S, cmn = (m.w1 + S - 1u) / S, end = m.p0 + m.nrec;
    static uint8_t buf[MAXS][F_CH][F_REC];
    uint64_t bad = 0;
    {
        uint32_t u0 = g_mu[q];
        uint32_t cn = cmn - u0 < F_CH ? cmn - u0 : F_CH, co = u0 < cmo ? (cmo - u0 < F_CH ? cmo - u0 : F_CH) : 0;
        if (co) f_run_read(q, m.so, cmo, u0, co, buf[q]);
        uint8_t rec[F_REC];
        f_wbegin(q, m.sn, cmn, u0, cn);
        for (uint32_t u = 0; u < cn; u++) {
            uint32_t g = f_wgid(q, u), i = g - m.sn, prov = PADGID;
            memset(rec, 0, F_REC);
            uint32_t pad = F_NOENT; memcpy(rec + 8, &pad, 4); memcpy(rec + 12, &i, 4);
            if (u < co) {
                uint64_t from_old = hd_cmp_a(m.p0, i);
                hd_cmov_buf(from_old, rec, buf[q][u], F_REC);
                uint32_t og; memcpy(&og, buf[q][u], 4);
                hd_cmov_u32(from_old, &prov, og);
            }
            if (i >= m.p0 && i < end) {                  /* i and end are in S(D): the record's place in the stage is public to it */
                const uint8_t *st = F_ST(m.stage_off + (i - m.p0));
                memcpy(rec, st + 8, F_REC);
                uint32_t qs; memcpy(&qs, st + 8 + 12, 4);
                uint32_t es; memcpy(&es, st + 8 + 8, 4);
                bad |= (uint64_t)((qs ^ i) | (es ^ m.ent));
            }
            memcpy(rec, &g, 4); memcpy(rec + 4, &prov, 4);
            f_wone(q, u, hd_cmp_a(m.w1, i), rec);
            t_code_of(rec, g_mcode[q][u]);
            g_mlive[q][u] = t_record_live(rec);
        }
        /* the chunk's code blocks, when the new width has them. F_CH is a multiple of 36, so a chunk holds whole code blocks
         * but the last. Their number is a function of w1, which S(D) holds. */
        uint32_t kn = t_has(m.w1) ? t_k(m.w1) : 0u;
        if (kn) {
            uint32_t j0 = u0 / T_CPB, j1 = (u0 + cn + T_CPB - 1u) / T_CPB;
            if (j1 > kn) j1 = kn;                        /* clamp-ok: a chunk's code blocks end at the run's last one */
            f_wbegin(q, m.sn, cmn + kn, cmn + j0, j1 - j0);
            for (uint32_t j = j0; j < j1; j++) {
                uint8_t cb[F_REC]; memset(cb, 0, F_REC); t_live_init(cb);
                uint32_t g = f_wgid(q, j - j0); memcpy(cb, &g, 4);
                for (uint32_t c = 0; c < T_CPB; c++) {
                    uint32_t u = T_CPB * j + c;
                    if (u >= u0 + cn) break;
                    memcpy(cb + 8u + T_CB * c, g_mcode[q][u - u0], T_CB);
                    t_live_set(cb, c, 1u, g_mlive[q][u - u0]);
                }
                f_wone(q, j - j0, 1u, cb);
            }
        }
    }
    if (bad) HD_FATAL("h3u_move_mismatch");             /* a staged record that is not the one this run expects ends the boundary */
    g_mu[q] += F_CH;
    int more = g_mu[q] < cmn;
    F_PT();
    if (!more) { g_mu[q] = 0; __atomic_fetch_or(&g_f.mmask, 1u << q, __ATOMIC_ACQ_REL); }
    F_PT();
    f_m_exit();
    return more ? F_MORE : 0;
}

/* ---- the compaction of R's slots, and its lanes ---- */
static void f_slot_swap(uint64_t c, uint32_t a, uint32_t b) {
    uint8_t x[F_REC], y[F_REC];
    f_rec_read(a, x); f_rec_read(b, y);
    hd_cswap_buf(c, x, y, F_REC);
    f_rec_write(a, x); f_rec_write(b, y);
}
/* A leaf: slots read once and written once, whatever the network does inside. These are the slots' first touch, so a
 * record that leaves or that a delete tombstoned is cleared here. */
static void f_leaf_load(uint32_t base, uint32_t n) {
    uint8_t z[F_REC];
    for (uint32_t i = 0; i < n; i++) {
        f_rec_read(base + i, g_leaf[i]);
        const FTag &t = g_tag[base + i];
        memset(z, 0, F_REC);                             /* a tombstone keeps its stamp and carries the mark */
        memcpy(z + 8, g_leaf[i] + 8, 8);
        uint32_t mk = F_TOMBMARK; memcpy(z + 16, &mk, 4);
        hd_cmov_buf(hd_cmp_ne(t.fl & FL_TOMB, 0), g_leaf[i], z, F_REC);
        memset(z, 0, F_REC);
        hd_cmov_buf(hd_cmp_ne(t.fl & FL_LEAVE, 0), g_leaf[i], z, F_REC);
    }
}
static void f_leaf_store(uint32_t base, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) f_rec_write(base + i, g_leaf[i]);
    f_cyield();                                          /* after each leaf, stored whole */
}
static void f_hoff(uint32_t base, uint32_t n, uint32_t z) {
    if (n <= F_LEAF) {
        f_leaf_load(base, n);
        FMem M = {&g_leaf[0][0], F_REC, base, g_mk};
        if (n > 1) f_moff(M, base, n, z);
        f_leaf_store(base, n);
        return;
    }
    uint32_t half = n >> 1, mid = base + half;
    uint64_t m = g_mk[mid] - g_mk[base];
    uint32_t zl = z & (half - 1u), zr = (z + (uint32_t)m) & (half - 1u);
    f_hoff(base, half, zl); f_hoff(mid, half, zr);
    uint64_t s = hd_cmp_ae((uint64_t)(zl + (uint32_t)m), (uint64_t)half) ^ hd_cmp_ae((uint64_t)z, (uint64_t)half);
    for (uint32_t i = 0; i < half; i++) { f_slot_swap(s ^ hd_cmp_ae((uint64_t)i, (uint64_t)zr), base + i, mid + i); f_cytick(); }
}
static void f_hcompact(uint32_t base, uint32_t n) {
    if (n <= 1) return;
    if (n <= F_LEAF) {
        f_leaf_load(base, n);
        FMem M = {&g_leaf[0][0], F_REC, base, g_mk};
        f_mcompact(M, base, n);
        f_leaf_store(base, n);
        return;
    }
    size_t n1 = f_fp2(n), n2 = n - n1;
    if (!n2) { f_hoff(base, n, 0); return; }
    uint64_t m = g_mk[base + n2] - g_mk[base];
    f_hcompact(base, (uint32_t)n2);
    f_hoff(base + (uint32_t)n2, (uint32_t)n1, (uint32_t)((n1 - n2 + (size_t)m) & (n1 - 1)));
    for (uint32_t i = 0; i < n2; i++) { f_slot_swap(hd_cmp_ae((uint64_t)i, m), base + i, base + (uint32_t)n1 + i); f_cytick(); }
}
/* Survivors to the slots' front, in order; the tags take the same permutation. The next N updates use slots [C, F).
 * one ecall in steps fixed by F, with a query admitted between them (f_cyield): the slot compaction after each leaf and each F_CYR
 * swaps, the tag compaction each F_CYR swaps, the lanes after each chunk of the other bank. The step claim is held throughout, so no
 * other maintenance step and no second compaction runs inside it; updates still wait for the whole boundary (u_dir refuses while inb). */
int ecall_f_b_compact(void) {
    FClaim cl(&g_f.sclaim); F_REQ(cl.ok);
    F_REQ(g_f.inb && g_f.bnext == g_f.nbatches && g_f.bmi == g_f.nmoves);
    if (!f_m_enter()) return F_EPHASE;
    F_ADMIT(12, 0, 0);
    F_HOOK(2);
    uint32_t F = g_f.F;
    FPH(PH_COMPACT);
    g_f.in_cmp = 1; g_f.cyn = 0; g_f.cytick = 0; g_f.cytag = 0;
    uint64_t acc = 0;
    for (uint32_t s = 0; s < F; s++) {
        g_mk[s] = acc;
        acc += hd_cmp_ne(g_tag[s].fl & FL_OCC, 0) & hd_cmp_eq(g_tag[s].fl & FL_LEAVE, 0);
    }
    g_mk[F] = acc;
    if (acc > g_f.C) HD_FATAL("h3f_compact_above_C");
    f_hcompact(0, F);
    f_cyield();
    FMem M = {(uint8_t *)g_tag, sizeof(FTag), 0, g_mk};
    g_f.cytag = 1;
    f_mcompact(M, 0, F);
    g_f.cytag = 0;
    f_cyield();
    /* The surviving rows' keys were spent on the slot sort: each record's stamp names it again, in f_lanes. */
    FPH(PH_LANES);
    f_lanes((uint32_t)acc, g_rbank ^ 1u);                /* the other bank and the other g_pid; queries read the live ones */
    FPH(PH_END);
    g_f.in_cmp = 0;
    g_f.k++;
    g_f.boundaries++;
    F_PT();
    /* the flip, one step under the exclusion with no yield inside it: the new chunks and g_pid live, the old entries gone, the boundary over */
    __atomic_store_n(&g_rbank, g_rbank ^ 1u, __ATOMIC_SEQ_CST);
    g_f.inb = 0;
    g_old_n = 0;                                         /* the flip: queries now read the new entries */
    f_m_exit();
    return 0;
}
/* Every chunk of bank b rebuilt from the slots: a fixed pass. Fresh nonce for each rewritten chunk, in f_chunk_put. inside the
 * compaction, b is the bank not live and g_pid[b] its shadow; a yield follows each chunk once it is sealed and copied out, never one
 * inside a chunk. At setup b is the live bank and f_cyield returns at once. */
static void f_lanes(uint32_t nocc, uint32_t b) {
    uint8_t rec[F_REC];
    const uint32_t per = f_lanes_per_chunk();
    g_f.cybuild = b;
    for (uint32_t s = 0; s < g_f.F; s++) {
        f_rec_read(s, rec);
        FTag &t = g_tag[s];
        uint32_t ent, q; memcpy(&ent, rec + 8, 4); memcpy(&q, rec + 12, 4);
        uint64_t occ = hd_cmp_a(nocc, s);
        uint64_t key = UINT64_MAX;
        hd_cmov_u64(occ, &key, ((uint64_t)ent << 32) | q);
        t.key = key; t.slot = s; t.mv = 0; g_pid[b][s] = t.pid;
        uint32_t fl = 0; hd_cmov_u32(occ, &fl, t.fl & (FL_OCC | FL_TOMB));
        t.fl = fl;
        f_lanes_put(b, s, rec, ent, occ & hd_cmp_eq(t.fl & FL_TOMB, 0));
        if ((s + 1u) % per == 0 && s + 1u < g_f.F) f_cyield();   /* the chunk is sealed and copied out (f_lanes_put) */
    }
    f_lanes_flush(b);
}

/* ---- test only: every entity's records where they should be, in the state its history left them; returns the number wrong. del: the
 * q deleted from this entity, sorted. A deleted record carries the mark and an empty body, wherever it now is; a live record does not. ---- */
/* a test entry point runs only in an F_TEST build, and there only between operations: under the step claim and the exclusion, so
 * it cannot overlap a maintenance step or a query. In the deployed build it returns its refusal value, which every check reads as a
 * failure, and the compiler drops the body. */
#ifdef F_TEST
struct FTestG { bool ok; FClaim cl; FTestG() : ok(false), cl(&g_f.sclaim) { ok = cl.ok && f_m_enter(); } ~FTestG() { if (ok) f_m_exit(); } };
#define F_TESTONLY(refusal) FTestG tg_; if (!tg_.ok) return (refusal)
#else
#define F_TESTONLY(refusal) return (refusal)
#endif
#ifdef T_LME
#ifdef F_TEST
/* Setup-only F_TESTONLY guard: the running-store exclusion cannot admit this
 * pre-init image setter. The lifecycle claim excludes init and setup loads. */
struct TLMEInitG {
    FClaim cl; bool ok;
    TLMEInitG() : cl(&g_lifeclaim), ok(cl.ok && __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) <= L_CFG) {}
};
#undef F_TESTONLY
#define F_TESTONLY(refusal) TLMEInitG tg_; if (!tg_.ok) return (refusal)
#endif
int ecall_t_lme_image(const uint8_t *img, uint64_t nrec, const uint32_t *first, uint32_t nent) {
    F_TESTONLY(-9);
    if (!nrec || nrec > UINT32_MAX || !nent || nent == UINT32_MAX ||
        !F_OUTSIDE(img, nrec * 792u) || !F_OUTSIDE(first, ((uint64_t)nent + 1u) * 4u)) return 1;
    if (first[0] != 0u || first[nent] != nrec) return 1;
    for (uint32_t e = 0; e < nent; e++) if (first[e] > first[e + 1u] || first[e + 1u] > nrec) return 1;
    g_lme_img = img; g_lme_first = first; g_lme_nrec = nrec; g_lme_nent = nent; g_lme_code_bad = 0;
    return 0;
}
#ifdef F_TEST
#undef F_TESTONLY
#define F_TESTONLY(refusal) FTestG tg_; if (!tg_.ok) return (refusal)
#endif
int ecall_t_lme_query(const int8_t *q, const uint8_t *lut) {
    F_TESTONLY(-9);
    if (!F_OUTSIDE(q, EMB) || !F_OUTSIDE(lut, sizeof(g_lme_lut))) return 1;
    memcpy(g_query, q, EMB); memcpy(g_lme_lut, lut, sizeof(g_lme_lut));
    g_lme_query_set = true;
    return 0;
}
#endif
/* Test codebooks are in the int8 vector's space. Copy once to avoid a host
 * changing values between range validation and installation. No setup readers
 * exist before init; the lifecycle claim excludes init and concurrent loads. */
int ecall_t_pq_load(const int16_t *cb) {
#ifndef F_TEST
    (void)cb; return -9;
#else
    /* F_TESTONLY's running-store guard is intentionally inapplicable here:
     * this test entry is admitted only before store initialization. */
    FClaim lc(&g_lifeclaim); if (!lc.ok) return 1;
    if (__atomic_load_n(&g_life, __ATOMIC_SEQ_CST) > L_CFG) return 3;
    if (!F_OUTSIDE(cb, sizeof(g_pq_cb))) return 1;
    int16_t tmp[F_PQ_M][16][16]; memcpy(tmp, cb, sizeof(tmp));
    for (uint32_t m = 0; m < F_PQ_M; m++)
        for (uint32_t k = 0; k < 16u; k++)
            for (uint32_t d = 0; d < 16u; d++)
                if (tmp[m][k][d] < -127 || tmp[m][k][d] > 127) return 1;
    memcpy(g_pq_cb, tmp, sizeof(tmp)); g_pq_ready = true;
    return 0;
#endif
}
static bool f_body_empty(const uint8_t *rec) { for (uint32_t i = 20; i < F_REC; i++) if (rec[i]) return false; return true; }
/* Opt-in test diagnostics only. Slot is the logical record slot; UINT32_MAX
 * denotes an entity-level directory fault. The default expands to the original
 * increment and emits no debug output. */
#if defined(F_VERIFY_FAULTS) && F_VERIFY_FAULTS
#define F_VERIFY_BAD(slot, check) do { bad++; F_DBG("VERIFY_FAULT entity=%u slot=%u check=%s run_p=%u size=%u has_codes=%u\n", ent, (uint32_t)(slot), check, o.p, o.size, (uint32_t)t_has(o.p)); } while (0)
#else
#define F_VERIFY_BAD(slot, check) bad++
#endif
uint32_t ecall_f_verify(uint32_t ent, uint32_t *size_out, const uint32_t *del, uint32_t ndel) {
    F_TESTONLY(UINT32_MAX);
    if (ent >= g_f.nU || (size_out && !F_OUTSIDE(size_out, 4u)) || (ndel && !F_OUTSIDE(del, (uint64_t)ndel * 4u))) return UINT32_MAX;
    FDirCtx x; memset(&x, 0, sizeof(x));
    x.op = OP_READ;
    FDirE o = f_dir(ent, x);
    if (size_out) *size_out = o.size;
    uint32_t bad = 0, n = o.size < o.p ? o.size : o.p;
    if (o.p > o.w || o.cohort >= g_f.ncoh || g_coh[o.cohort].width != o.w) F_VERIFY_BAD(UINT32_MAX, "directory");
    for (uint32_t q = 0; q < n; q++) {
        uint8_t rec[F_REC];
        f_read_one(o.start + q, rec);
        uint32_t g, e, qq; memcpy(&g, rec, 4); memcpy(&e, rec + 8, 4); memcpy(&qq, rec + 12, 4);
        if (g != o.start + q || e != ent || qq != q) F_VERIFY_BAD(q, "run_stamp");
        uint32_t mk; memcpy(&mk, rec + 16, 4);
        bool dead = std::binary_search(del, del + ndel, q);
        if ((mk == F_TOMBMARK) != dead || (dead && !f_body_empty(rec))) F_VERIFY_BAD(q, "run_record");
    }
    for (uint32_t q = n; q < o.size; q++) {
        uint64_t key = ((uint64_t)ent << 32) | q; uint32_t hit = 0;
        bool dead = std::binary_search(del, del + ndel, q);
        for (uint32_t s = 0; s < g_f.F; s++) if (g_tag[s].key == key && (g_tag[s].fl & FL_OCC)) {
            hit++;
            uint8_t rec[F_REC]; uint32_t mk;
            f_pay_read(g_tag[s].pid, rec);
            memcpy(&mk, rec + 16, 4);
            if (((g_tag[s].fl & FL_TOMB) != 0) != dead || (mk == F_TOMBMARK) != dead || (dead && !f_body_empty(rec))) F_VERIFY_BAD(q, "buffer_record");
        }
        if (hit != 1) F_VERIFY_BAD(q, "buffer_key_count");
    }
    /* every code slot of the run holds the code of the run block it stands for, padding included. */
    if (t_has(o.p)) {
        uint32_t S = g_f.S, cm = t_cm(o.p), kk = t_k(o.p);
        for (uint32_t xs_ = 0; xs_ < S; xs_++) {
            uint32_t d = (xs_ + S - o.start % S) % S, pq = o.p > d ? (o.p - d + S - 1u) / S : 0u;
            for (uint32_t j = 0; j < kk; j++) {
                uint8_t cb[F_REC], rec[F_REC], code[T_CB];
                uint32_t gc = o.start + S * cm + d + S * j, g;
                f_read_one(gc, cb);
                memcpy(&g, cb, 4);
                if (g != gc) F_VERIFY_BAD(d + S * T_CPB * j, "code_block_stamp");
                for (uint32_t c = 0; c < T_CPB; c++) {
                    uint32_t u = T_CPB * j + c;
                    uint32_t live = 0, rq = d + S * u;
                    if (u < pq) {
                        f_read_one(o.start + rq, rec);
                        t_code_of(rec, code);
                        if (memcmp(code, cb + 8u + T_CB * c, T_CB)) F_VERIFY_BAD(rq, "code_content");
                        live = (uint32_t)(hd_cmp_a(n, rq) & t_record_live(rec));
                        /* Independent expected liveness from the replay's delete list. */
                        uint32_t expected = rq < n && !std::binary_search(del, del + ndel, rq);
                        if (live != expected) F_VERIFY_BAD(rq, "live_vs_delete");
                    }
                    if (t_live_get(cb, c) != live) F_VERIFY_BAD(rq, "code_bit_vs_record");
                }
            }
        }
    }
    return bad;
}
#undef F_VERIFY_BAD
/* Test only: every step-th occupied row's record in the payload ORAM, by its stamp, and the ids still a permutation of F. Wrong rows returned. */
uint32_t ecall_f_pay_check(uint32_t step) {
    F_TESTONLY(UINT32_MAX);
    if (step == 0u) return UINT32_MAX;
    uint32_t bad = 0;
    for (uint32_t s = 0; s < g_f.F; s += step) {
        if (!(g_tag[s].fl & FL_OCC)) continue;
        uint8_t rec[F_REC];
        f_pay_read(g_tag[s].pid, rec);
        uint64_t st; memcpy(&st, rec + 8, 8);
        uint64_t want = (g_tag[s].key >> 32) | (g_tag[s].key << 32);
        if (st != want) bad++;
        if (g_tag[s].fl & FL_TOMB) { uint32_t mk; memcpy(&mk, rec + 16, 4); if (mk != F_TOMBMARK) bad++; }
    }
    static uint32_t seen[(F_FMAX + 31u) / 32u];
    memset(seen, 0, sizeof(seen));
    for (uint32_t s = 0; s < g_f.F; s++) { uint32_t p = g_tag[s].pid; if (p >= g_f.F || (seen[p / 32u] >> (p % 32u) & 1u)) bad++; else seen[p / 32u] |= 1u << (p % 32u); }
    return bad;
}
uint64_t ecall_f_stat(uint32_t what) {
    F_TESTONLY(UINT64_MAX);                              /* stat 17 is the update's run-or-R choice, so the deployed build has no stat */
    switch (what) {
        case 0: return (uint64_t)g_f.region; case 1: return g_f.nmoves; case 2: return g_f.mism; case 3: return g_f.stale_total;
        case 4: return g_f.passes_total; case 5: return g_f.ncoh; case 6: return g_f.list_next; case 7: return g_f.bump;
        case 8: return g_f.wl; case 9: return g_f.pos; case 10: return g_f.npe; case 11: { uint64_t c = 0; for (uint32_t s = 0; s < g_f.F; s++) c += g_tag[s].fl & FL_OCC; return c; }
        case 12: { uint64_t c = 0; for (uint32_t i = 0; i < g_f.nmoves; i++) c += g_mv[i].p0 + g_mv[i].w1; return c; }
        case 13: { uint64_t c = 0; for (uint32_t i = 0; i < g_f.nmoves; i++) c += g_mv[i].nrec; return c; }
        case 17: return g_u.in_run; case 18: return g_f.nrec_max; case 19: return g_old_peak;
        case 14: return g_f.dirops; case 15: return g_f.listops; case 16: return g_f.passes_b;
        case 23: return g_e_ref_r;
        case 21: return g_f.cyn; case 22: return g_rbank;   /* the last compaction's yields; the live bank */
        default: return 0;
    }
}

/* The query's directory read: start, p and W, for the read that follows. Changes no logical state. Inside a boundary the entity's
 * first rewrite in g_old names what the boundary found: a full pass, whose length is the count of rewrites so far, public in S(D). */
int ecall_f_qdir(uint32_t ent, uint32_t *out) {
    F_REQ(ent < g_f.nU);                                 /* before the claim and any directory access */
    F_REQ(F_OUTSIDE(out, 16u));
    F_REQ(f_q_enter());
    /* no step of an earlier query is still in flight (f_q_close checked it; this holds it as an invariant), and no step of this one
     * can enter until the directory read is done and the generation is published at the end. */
    if (__atomic_load_n(&g_qinfl, __ATOMIC_SEQ_CST)) { __atomic_store_n(&g_f.qact, 0u, __ATOMIC_SEQ_CST); return F_EPHASE; }
    F_ADMIT(13, ent, 0);
    F_HOOK(10);
    FDirCtx x; memset(&x, 0, sizeof(x));
    x.op = OP_READ;
    FDirE o = f_dir(ent, x);
    g_f.dirops--;
    uint64_t hit = 0;
    for (uint32_t i = 0; i < g_old_n; i++) {
        const FOld &h = g_old[i];
        uint64_t m = hd_cmp_eq(h.ent, ent) & (hit ^ 1u);
        hd_cmov_u32(m, &o.start, h.start); hd_cmov_u32(m, &o.p, h.p); hd_cmov_u32(m, &o.w, h.w);
        hit |= m;
    }
#ifdef T_WOVR_FROM
    if (o.w == T_WOVR_FROM) o.w = T_WOVR_TO;          /* bench only: an entity of width FROM read at width TO */
#endif
    g_q.ent = ent; g_q.start = o.start; g_q.p = o.p; g_q.w = o.w; g_q.nids = 0;
    /* the read's form, from W alone (the bench's force switch times both forms at one width) */
    uint32_t force = __atomic_load_n(&g_t.force, __ATOMIC_SEQ_CST);
    g_q.tt = force == 1u ? 0u : force == 2u ? 1u : (uint32_t)(o.w >= g_t.thr);
    {   /* refused, not clamped; W and the form are public, so is the refusal */
        uint64_t cmw = ((uint64_t)o.w + g_f.S - 1u) / g_f.S, part = g_q.tt ? (uint64_t)g_t.rr : cmw;
        if ((!g_q.tt && cmw > F_RUNMAX) || (uint64_t)g_f.S * part + (uint64_t)g_f.S * F_RCAND > F_MERGEMAX) { f_q_exit(); return F_EWIDTH; }
    }
    out[0] = 0; out[1] = 0; out[2] = o.w; out[3] = g_q.tt;   /* the width and the form are public; the run stays here */
    F_HOOK(18);                                          /* a host may hold the directory step here, its fields written */
    uint64_t gen = f_q_words();
    __atomic_store_n(&g_qready, gen, __ATOMIC_RELEASE);    /* the query is open to its steps only now */
    return 0;
}
static int f_qact(void) { return (int)__atomic_load_n(&g_f.qact, __ATOMIC_SEQ_CST); }
FQStep::FQStep(int k_, uint32_t b_) : ok(false), k(k_), b(b_), gen(0) { ok = f_qs_enter(k_, b_, &gen); }
FQStep::~FQStep() { if (ok) f_qs_exit(k, b, gen); }
/* The arguments of a query's later steps, from enclave memory. no clamp; the directory step refused a full read past its bound,
 * and p <= W holds for every entry, so either failing is a fault. */
static void f_q_args(uint32_t *ent, uint32_t *sg, uint32_t *p, uint32_t *W, uint32_t *S) {
    uint32_t w = g_q.w;
    if (!g_q.tt && (w + g_f.S - 1u) / g_f.S > F_RUNMAX) HD_FATAL("h3v_width_over_bound");
    uint32_t pp = g_q.p;
    if (pp > w) HD_FATAL("h3v_p_over_w");
    *ent = g_q.ent; *sg = g_q.start; *p = pp; *W = w; *S = g_f.S;
}
