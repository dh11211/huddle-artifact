/* one entity read through batched Circuit ORAM with a recursive position map, plus an oblivious scan of an
 * overflow region R, inside one enclave. Links the d3j hd_circuit_oram.cpp with the trace and test additions (patched in).
 *
 * Store layout. S shards (1 or 7); global block g lives on shard g % S as local block g / S. Each shard has a data ORAM
 * (level 0) and L map ORAMs: level k holds FAN = 230 leaf labels of level k-1 per 921-byte block, and the top level's
 * labels sit in a flat in-enclave array scanned in full by hd_coram_batch_labels. An entity of class width W owns W
 * consecutive global blocks (its records, then padding records), so on each shard it owns a run of at most
 * cmax = ceil(W / S) consecutive local blocks, and the map entries of that run lie in at most two map blocks per level.
 *
 * Per query and shard, with public counts only: one flat scan of the top map for 2 ids; 2 accesses per map level, each
 * rewriting the run's entries inside the block by a full in-block scan; cmax data accesses; exact scores of the cmax
 * records. Then a scan of all of R with an entity mask, and one fixed 1024-wide bitonic merge. No branch or address
 * inside the enclave depends on the entity; the host sees path reads at fresh random leaves.
 *
 * Per-id mode (the scan arm's rerank): n arbitrary ids, each with its own lookup at every level. */
#include "Enclave_t.h"
#include "bench_common.h"
#include "hd_circuit_oram.h"
#include "hd_oblivious.h"
#include "hd_fatal.h"
#include "hd_rand.h"
#include "sgx_trts.h"
#include "ipp/ippcp.h"
#include <immintrin.h>
#ifdef H3F
#include <algorithm>
#include "setup_a.h"
#include <vector>
static int f_qact(void);
static uint32_t f_live_bank(void);
struct FQStep { bool ok; int k; uint32_t b; uint64_t gen; FQStep(int k_, uint32_t b_); ~FQStep(); };
struct FSetupG { bool ok; explicit FSetupG(uint32_t allowed); ~FSetupG(); };
static void f_q_args(uint32_t *ent, uint32_t *sg, uint32_t *p, uint32_t *W, uint32_t *S);
#ifndef F_K
#define F_K 10u                 /* the answer length, fixed by the build, not by the olen the host passes */
#endif
static_assert(F_K >= 1u && F_K <= 64u, "h3v: answer length");
#endif

volatile uint32_t g_hd_bw_query_active = 0;
volatile uint64_t g_hd_bw_bytes_in[HD_BW_N_LANES]  = {0};
volatile uint64_t g_hd_bw_bytes_out[HD_BW_N_LANES] = {0};

#define BS        (CORAM_META_SIZE + HD_DATA_BLOCK_SIZE)
#define FAN       230u
#define MAXS      7u
#define MAXL      2u
#define NOR       (MAXL + 1u)
#define STASH_CAP 64u
#define DMAX      23u
#define ZZ        4u
#define MAXC      216u                 /* largest run per shard; also the per-id batch limit (213) padded to 8 */
#ifndef VER_POOL
#define VER_POOL  19700000u            /* node versions: one 2^23-leaf tree, its maps and three R payload trees */
#endif
#define TOP_POOL  (1u << 18)
#define EMB       768u                 /* signed int8 vector, bytes 24..791 */
#include "record_pq.inc"

struct Shard {
    HdCoramState o[NOR];
    uint32_t n[NOR], L, S, q, ready;
    uint64_t mism;
    int32_t  key[MAXC];
    uint32_t gid[MAXC];
    uint32_t cmax;
};
static Shard g_sh[MAXS];
static uint8_t  g_stash[MAXS][NOR][STASH_CAP * BS] __attribute__((aligned(64)));
static uint8_t  g_path[MAXS][NOR][(DMAX + 1) * ZZ * BS] __attribute__((aligned(64)));
static uint8_t  g_hold[MAXS][NOR][BS], g_write[MAXS][NOR][BS], g_result[MAXS][NOR][BS];
static uint8_t  g_nodeenc[MAXS][NOR][ZZ * BS + HD_AUTH_OVERHEAD];
static uint32_t g_deep[MAXS][NOR][DMAX + 2], g_targ[MAXS][NOR][DMAX + 2];
static int32_t  g_deepp[MAXS][NOR][DMAX + 2], g_targp[MAXS][NOR][DMAX + 2];
static uint32_t g_buf[MAXS][NOR][FAN];
static uint64_t g_ver[VER_POOL];
static uint32_t g_top[TOP_POOL];
static uint64_t g_ver_used;
static uint32_t g_top_used;
static int8_t   g_query[EMB] __attribute__((aligned(32)));
#ifdef T_LME
static bool g_lme_query_set;
alignas(32) static uint8_t g_lme_lut[50][16];
#endif

static inline uint32_t div_s(uint32_t x, uint32_t S) { return S == 7u ? x / 7u : x; }   /* S is public */
static inline uint32_t mod_s(uint32_t x, uint32_t S) { return S == 7u ? x % 7u : 0u; }
static inline uint32_t dpos(uint32_t n) { uint32_t d = 1; while ((1u << d) < n) d++; return d; }

static void make_record(uint32_t gid, uint8_t *out) {
    uint64_t x = 0x9E3779B97F4A7C15ull * ((uint64_t)gid + 1u) | 1u;
    memcpy(out, &gid, 4);
    for (uint32_t k = 4; k < HD_DATA_BLOCK_SIZE; k += 8) {
        uint64_t r = bench_xs(&x);
        uint32_t rem = HD_DATA_BLOCK_SIZE - k;
        memcpy(out + k, &r, rem < 8 ? rem : 8);
    }
    rec_seal_code(out);
}

/* ---- setup ---- */

/* Geometry: level 0 has n blocks in a 2^D0-leaf tree; level k >= 1 has ceil(n_{k-1} / FAN) blocks, one per leaf. */
#ifdef H3F
static int ecall_h3b_alloc_a_in(uint32_t q, uint32_t S, uint32_t n, uint32_t D0, uint32_t L,
                    uint8_t *t0, uint64_t b0, uint8_t *t1, uint64_t b1, uint8_t *t2, uint64_t b2);
int ecall_h3b_alloc(uint32_t q, uint32_t S, uint32_t n, uint32_t D0, uint32_t L,
                    uint8_t *t0, uint64_t b0, uint8_t *t1, uint64_t b1, uint8_t *t2, uint64_t b2) {
    FSetupG sg(1u << 0); if (!sg.ok) return -9;
    AControl ac; if (!ac.ok) return -9;
    a_alloc(q,S,n,D0,L,t0,b0,t1,b1,t2,b2);
    uint64_t need=0; uint32_t nn=n;
    for(uint32_t k=0;k<=L;k++) { need+=(2ull << (k ? dpos(nn) : D0))-1u; if(k<L) nn=nn/230u+(nn%230u!=0u); }
    if(need > VER_POOL-g_ver_used || nn > TOP_POOL-g_top_used) HD_FATAL("setup_a_pools");
    int rc = ecall_h3b_alloc_a_in(q,S,n,D0,L,t0,b0,t1,b1,t2,b2);
    if (rc != 0) HD_FATAL("setup_a_body_failed");
    a_alloc_done(q); return rc;
}
static int ecall_h3b_alloc_a_in(uint32_t q, uint32_t S, uint32_t n, uint32_t D0, uint32_t L,
                    uint8_t *t0, uint64_t b0, uint8_t *t1, uint64_t b1, uint8_t *t2, uint64_t b2) {
#else
int ecall_h3b_alloc(uint32_t q, uint32_t S, uint32_t n, uint32_t D0, uint32_t L,
                    uint8_t *t0, uint64_t b0, uint8_t *t1, uint64_t b1, uint8_t *t2, uint64_t b2) {
#endif
#ifdef H3F
    FSetupG sg_(7u); if (!sg_.ok) return -9;
#endif
    if (q >= MAXS || (S != 1u && S != 7u) || L < 1u || L > MAXL || D0 > DMAX || n < 2u) return -1;
    Shard *s = &g_sh[q];
#ifndef H3F
    pq_init();  /* standalone bench: before its first record load */
#endif
    memset(s, 0, sizeof(*s));
    s->S = S; s->q = q; s->L = L;
    uint8_t *tr[NOR] = {t0, t1, t2};
    uint64_t by[NOR] = {b0, b1, b2};
    s->n[0] = n;
    for (uint32_t k = 1; k <= L; k++) {
        s->n[k] = (s->n[k - 1] + FAN - 1u) / FAN;
        if (s->n[k] < 2u) return -2;                       /* every map level must hold two blocks */
    }
    if (s->n[L] > TOP_POOL - g_top_used) return -3;
    for (uint32_t k = 0; k <= L; k++) {
        HdCoramState *st = &s->o[k];
        uint32_t D = k == 0 ? D0 : dpos(s->n[k]);
        if (D > DMAX) return -4;
        uint64_t nodes = (2ull << D) - 1u;
        if (!tr[k] || by[k] < nodes * (ZZ * BS + HD_AUTH_OVERHEAD) || !sgx_is_outside_enclave(tr[k], by[k])) return -5;
        if (g_ver_used + nodes > VER_POOL) return -6;
        st->N = 1u << D; st->Z = ZZ; st->data_size = HD_DATA_BLOCK_SIZE; st->stash_cap = STASH_CAP;
        st->stash = g_stash[q][k]; st->tree_storage = tr[k]; st->merkle_storage = NULL;
        st->deepest = g_deep[q][k]; st->target = g_targ[q][k];
        st->deepest_pos = g_deepp[q][k]; st->target_pos = g_targp[q][k];
        st->path_buf = g_path[q][k]; st->hold_block = g_hold[q][k]; st->write_block = g_write[q][k];
        st->result_block = g_result[q][k]; st->node_enc_buf = g_nodeenc[q][k];
        st->versions = &g_ver[g_ver_used]; g_ver_used += nodes;
        st->posmap = NULL;
        hd_coram_init(st);
        st->tree_id = (uint16_t)(0xC000u | (q << 4) | k);
        if (k == L) { st->posmap = &g_top[g_top_used]; g_top_used += s->n[L]; st->posmap_n = s->n[L]; }
    }
    return 0;
}

static void place(Shard *s, uint32_t k, uint32_t id, const uint8_t *payload) {
    uint32_t leaf = hd_coram_bulk_place(&s->o[k], id, payload);
    if (k == s->L) { s->o[k].posmap[id] = leaf; return; }
    uint32_t *b = g_buf[s->q][k + 1];
    b[id % FAN] = leaf;
    if (id % FAN == FAN - 1u || id == s->n[k] - 1u) {
        uint8_t blk[HD_DATA_BLOCK_SIZE];
        memset(blk, 0, sizeof(blk));
        memcpy(blk, b, FAN * 4u);
        place(s, k + 1u, id / FAN, blk);
    }
}

#ifdef H3F
static void f_setup_block(uint32_t q, uint32_t local, uint8_t *rec);
#endif
/* Setup-time load, one thread per shard. Not oblivious. */
#ifdef H3F
static int ecall_h3b_load_a_in(uint32_t q);
int ecall_h3b_load(uint32_t q) {
    FSetupG sg(1u << 2); if (!sg.ok) return -9;
    a_load(q);
    int rc = ecall_h3b_load_a_in(q);
    if (rc < 0) HD_FATAL("setup_a_body_failed");
    a_loaded(q); return rc;
}
static int ecall_h3b_load_a_in(uint32_t q) {
#else
int ecall_h3b_load(uint32_t q) {
#endif
#ifdef H3F
    FSetupG sg_(4u); if (!sg_.ok) return -9;
    if (q >= MAXS || !g_sh[q].n[0]) return -8;
#endif
    Shard *s = &g_sh[q];
    for (uint32_t k = 0; k <= s->L; k++) hd_coram_fill_dummy(&s->o[k]);
    uint8_t rec[HD_DATA_BLOCK_SIZE];
    for (uint32_t id = 0; id < s->n[0]; id++) {
        make_record(id * s->S + q, rec);
#ifdef H3F
        f_setup_block(q, id, rec);
#endif
        place(s, 0, id, rec);
    }
    s->ready = 1;
    uint32_t occ = 0;
    for (uint32_t k = 0; k <= s->L; k++) occ += hd_coram_stash_count(&s->o[k]);
    return (int)occ;
}

#ifdef H3F
static void e_qlut(void);
#endif
void ecall_h3b_query_vec(uint64_t seed) {
#ifdef H3F
    FQStep st_(0, 0); if (!st_.ok) return;
#endif
#ifdef T_LME
    if (!g_lme_query_set)
#endif
    {   uint64_t x = seed | 1u;
        for (uint32_t i = 0; i < EMB; i += 8) { uint64_t r = bench_xs(&x); memcpy(g_query + i, &r, 8); } }
#ifdef H3F
    e_qlut();                                            /* R's table and the code tier's, from this query */
#endif
}

/* Diagnostic, not constant-time: largest stash occupancy over the shard's ORAMs. */
uint32_t ecall_h3b_stash(uint32_t q, uint32_t level) {
#if defined(H3F) && !defined(F_TEST)
    return UINT32_MAX;
#endif
#ifdef STASH_HIST
    if (level >= 1000) { uint32_t t = (level - 1000) / 200, s = (level - 1000) % 200;
        const HdCoramState *o = &g_sh[q].o[t];
        return s < 65 ? o->hist_pre[s] : (s >= 100 && s < 165 ? o->hist_post[s - 100] : 0); }
#endif
    return hd_coram_stash_count(&g_sh[q].o[level]); }
uint64_t ecall_h3b_mism(uint32_t q) {
#if defined(H3F) && !defined(F_TEST)
    return UINT64_MAX;
#endif
    return q < MAXS ? g_sh[q].mism : UINT64_MAX;
}

/* ---- in-block map updates ---- */

/* Rewrite the run [lo, lo + c) of child labels held in this map block (global entry index base + e): each entry of the
 * run gets fresh[t] and its old value goes to old_child[t], t = entry - lo. Every entry is compared with every lane. */
struct RangeCtx { uint32_t base, lo, c; uint32_t *old_child; const uint32_t *fresh; const uint32_t *lane; };
static void range_update(uint8_t *data, void *vctx) {
    RangeCtx *x = (RangeCtx *)vctx;
    uint32_t ent[FAN];
    memcpy(ent, data, FAN * 4u);
    uint32_t vec = (x->c + 7u) / 8u;
    for (uint32_t e = 0; e < FAN; e++) {
        __m256i tv = _mm256_set1_epi32((int)(x->base + e - x->lo)), ev = _mm256_set1_epi32((int)ent[e]);
        __m256i sel = _mm256_setzero_si256(), any = _mm256_setzero_si256();
        for (uint32_t k = 0; k < vec; k++) {
            __m256i lane = _mm256_load_si256((const __m256i *)(x->lane + 8 * k));
            __m256i valid = _mm256_load_si256((const __m256i *)(x->lane + MAXC + 8 * k));
            __m256i m = _mm256_and_si256(_mm256_cmpeq_epi32(tv, lane), valid);
            __m256i ov = _mm256_load_si256((const __m256i *)(x->old_child + 8 * k));
            _mm256_store_si256((__m256i *)(x->old_child + 8 * k), _mm256_blendv_epi8(ov, ev, m));
            sel = _mm256_or_si256(sel, _mm256_and_si256(m, _mm256_load_si256((const __m256i *)(x->fresh + 8 * k))));
            any = _mm256_or_si256(any, m);
        }
        __m128i sv = _mm_or_si128(_mm256_castsi256_si128(sel), _mm256_extracti128_si256(sel, 1));
        __m128i av = _mm_or_si128(_mm256_castsi256_si128(any), _mm256_extracti128_si256(any, 1));
        sv = _mm_or_si128(sv, _mm_srli_si128(sv, 8)); sv = _mm_or_si128(sv, _mm_srli_si128(sv, 4));
        av = _mm_or_si128(av, _mm_srli_si128(av, 8)); av = _mm_or_si128(av, _mm_srli_si128(av, 4));
        uint32_t mask = (uint32_t)_mm_cvtsi128_si32(av), nv = (uint32_t)_mm_cvtsi128_si32(sv);
        ent[e] = (ent[e] & ~mask) | nv;
    }
    memcpy(data, ent, FAN * 4u);
}

/* Rewrite one entry (index idx) of the block. */
struct EntryCtx { uint32_t idx, fresh, old; };
static void entry_update(uint8_t *data, void *vctx) {
    EntryCtx *x = (EntryCtx *)vctx;
    uint32_t ent[FAN];
    memcpy(ent, data, FAN * 4u);
    for (uint32_t e = 0; e < FAN; e++) {
        uint64_t m = hd_cmp_eq(e, x->idx);
        hd_cmov_u32(m, &x->old, ent[e]);
        hd_cmov_u32(m, &ent[e], x->fresh);
    }
    memcpy(data, ent, FAN * 4u);
}

static int32_t score_record(const uint8_t *rec) {
    const int8_t *v = (const int8_t *)(rec + F_VOFF);
    __m256i acc = _mm256_setzero_si256();
    for (uint32_t i = 0; i < EMB; i += 16) {
        __m256i a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(v + i)));
        __m256i b = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(g_query + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
    }
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    h = _mm_add_epi32(h, _mm_srli_si128(h, 8)); h = _mm_add_epi32(h, _mm_srli_si128(h, 4));
    return _mm_cvtsi128_si32(h);
}

static void fresh_leaves(uint32_t *f, uint32_t c, uint32_t N) {
    if (sgx_read_rand((uint8_t *)f, c * 4u) != SGX_SUCCESS) HD_FATAL("h3b_leaf_rng");
    for (uint32_t i = 0; i < c; i++) f[i] &= N - 1u;
}

/* ---- the entity read on one shard ---- */

/* sg: the entity's first global block (decrypted from the query inside the enclave); W: its public class width. */
/* First local block, on shard q, of the run that starts at global block sg, clamped so cmax blocks stay inside. */
static uint32_t run_start(const Shard *s, uint32_t sg, uint32_t cmax) {
    uint32_t S = s->S, r = mod_s(sg, S), delta = mod_s(s->q + S - r, S);
    uint32_t lo = div_s(sg + delta, S);
    hd_cmov_u32(hd_cmp_a(lo, s->n[0] - cmax), &lo, s->n[0] - cmax);
    return lo;
}

/* The map path for the run [lo0, lo0 + cmax) of the shard's data ORAM: one flat top scan for 2 ids, two map accesses
 * per level, each rewriting the run's labels in place. Returns the data blocks' old and fresh leaves. */
static void run_labels_p(Shard *s, uint32_t lo0, uint32_t cmax, uint32_t creal, uint32_t *oldv, uint32_t *newv);
static void run_labels(Shard *s, uint32_t lo0, uint32_t cmax, uint32_t *oldv, uint32_t *newv) {
    run_labels_p(s, lo0, cmax, cmax, oldv, newv);
}

/* As run_labels, but only the first creal of the cmax data blocks get fresh labels (creal is secret; cmax public).
 * Lanes creal..cmax-1 are masked in the in-block rewrite, so blocks past the run keep their labels. */
static void run_labels_p(Shard *s, uint32_t lo0, uint32_t cmax, uint32_t creal, uint32_t *oldv, uint32_t *newv) {
    uint32_t L = s->L, lo[NOR], c[NOR];
    lo[0] = lo0; c[0] = cmax;
    for (uint32_t k = 1; k <= L; k++) {
        lo[k] = lo[k - 1] / FAN; c[k] = 2u;
        hd_cmov_u32(hd_cmp_a(lo[k], s->n[k] - 2u), &lo[k], s->n[k] - 2u);
    }
    uint32_t ids[2] = {lo[L], lo[L] + 1u};
    alignas(32) uint32_t oldc[MAXC], fresh[MAXC], lane[2 * MAXC];
    hd_coram_batch_labels(&s->o[L], ids, 2, oldv, newv);
    for (uint32_t k = L; k >= 1u; k--) {
        uint32_t ch = k - 1u, cc = c[ch];
        uint32_t live = ch == 0 ? creal : cc;
        for (uint32_t u = 0; u < MAXC; u++) {
            lane[u] = u; oldc[u] = 0; fresh[u] = 0;
            lane[MAXC + u] = (uint32_t)(0u - (uint32_t)(hd_cmp_a(live, u) & hd_cmp_a(cc, u)));
        }
        fresh_leaves(fresh, cc, s->o[ch].N);
        for (uint32_t j = 0; j < 2u; j++) {
            RangeCtx x = {(lo[k] + j) * FAN, lo[ch], cc, oldc, fresh, lane};
            hd_coram_access_fn(&s->o[k], lo[k] + j, oldv[j], newv[j], range_update, &x);
        }
        memcpy(oldv, oldc, cc * 4u); memcpy(newv, fresh, cc * 4u);
    }
}

int ecall_h3b_entity(uint32_t q, uint32_t sg, uint32_t W) {
#if defined(H3F) && !defined(F_TEST)
    return -9;
#endif
    Shard *s = &g_sh[q];
    if (!s->ready) return -1;
    uint32_t S = s->S, cmax = (W + S - 1u) / S;
    if (cmax == 0 || cmax > MAXC || cmax > FAN || cmax + 2u > s->n[0]) return -2;
    s->cmax = cmax;
    uint32_t lo0 = run_start(s, sg, cmax);
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    run_labels(s, lo0, cmax, oldv, newv);
    uint32_t lo[1] = {lo0};
    uint8_t out[HD_DATA_BLOCK_SIZE];
    uint64_t mism = 0;
    for (uint32_t u = 0; u < cmax; u++) {
        uint32_t local = lo[0] + u, g = local * S + q, got;
        hd_coram_access_labels(&s->o[0], local, 'r', NULL, out, oldv[u], newv[u]);
        memcpy(&got, out, 4);
        mism |= (uint64_t)(got ^ g);
        int32_t sc = score_record(out);
        uint64_t mine = hd_cmp_a(W, g - sg);            /* g in [sg, sg + W) */
        int32_t key = INT32_MIN;
        hd_cmov_u32(mine, (uint32_t *)&key, (uint32_t)sc);
        s->key[u] = key; s->gid[u] = g;
    }
    s->mism |= mism;
    return 0;
}

/* Per-id mode: nids random local ids on this shard, each with its own lookup at every map level. */
int ecall_h3b_perid(uint32_t q, uint32_t nids, uint64_t seed) {
#if defined(H3F) && !defined(F_TEST)
    return -9;
#endif
    Shard *s = &g_sh[q];
    if (!s->ready || nids == 0 || nids > 213u) return -1;
    uint32_t L = s->L;
    uint32_t b[NOR][213];
    uint64_t x = seed | 1u;
    for (uint32_t i = 0; i < nids; i++) b[0][i] = (uint32_t)(bench_xs(&x) % s->n[0]);
    for (uint32_t k = 1; k <= L; k++) for (uint32_t i = 0; i < nids; i++) b[k][i] = b[k - 1][i] / FAN;
    uint32_t oldv[216], newv[216], fresh[216], oldc[216];
    hd_coram_batch_labels(&s->o[L], b[L], nids, oldv, newv);
    for (uint32_t k = L; k >= 1u; k--) {
        fresh_leaves(fresh, nids, s->o[k - 1].N);
        for (uint32_t i = 0; i < nids; i++) {
            EntryCtx ec = {b[k - 1][i] % FAN, fresh[i], 0};
            hd_coram_access_fn(&s->o[k], b[k][i], oldv[i], newv[i], entry_update, &ec);
            oldc[i] = ec.old;
        }
        memcpy(oldv, oldc, nids * 4u); memcpy(newv, fresh, nids * 4u);
    }
    uint8_t out[HD_DATA_BLOCK_SIZE];
    uint64_t mism = 0;
    for (uint32_t i = 0; i < nids; i++) {
        uint32_t got;
        hd_coram_access_labels(&s->o[0], b[0][i], 'r', NULL, out, oldv[i], newv[i]);
        memcpy(&got, out, 4);
        mism |= (uint64_t)(got ^ (b[0][i] * s->S + q));
    }
    s->mism |= mism;
    return 0;
}

/* ---- overflow region R: E3b's 4-bit PQ kernel with an entity mask ---- */

#define PM   50u
#define RBLK (PM * 16u + 128u)          /* 32 records: 800 bytes of codes, then 32 entity ids */
#ifdef H3F
/* the query's code table from the query vector and the codebook, in every build (drew R's table from the query seed).
 * lut[m][k] = sum_d cb[m][k][d] * q[16m + d] for m < 48, minus its row's minimum, then one right shift by the smallest count that brings
 * the table's largest entry under 256; rows 48 and 49 are zero (PM lanes, two zero nibbles). Every bound is public; the minimum, the
 * maximum and the shift count are taken by cmov and compare arithmetic, never a branch. Called from the vector step only, alone. */
alignas(32) static uint8_t g_qlut[PM][16];
static void e_qlut(void) {
    if (!g_pq_ready) HD_FATAL("e_qlut_codebook");
    static uint32_t v[F_PQ_M][16];
    uint32_t big = 0;
    for (uint32_t m = 0; m < F_PQ_M; m++) {
        uint32_t mn = 0xffffffffu;
        for (uint32_t k = 0; k < 16u; k++) {
            int32_t acc = 0;
            for (uint32_t d = 0; d < 16u; d++) acc += (int32_t)g_pq_cb[m][k][d] * (int32_t)g_query[16u * m + d];
            v[m][k] = (uint32_t)(acc + (1 << 21));           /* |acc| <= 16 * 127 * 128 < 2^21 */
            hd_cmov_u32(hd_cmp_a(mn, v[m][k]), &mn, v[m][k]);
        }
        for (uint32_t k = 0; k < 16u; k++) { v[m][k] -= mn; hd_cmov_u32(hd_cmp_a(v[m][k], big), &big, v[m][k]); }
    }
    uint32_t sh = 0;
    for (uint32_t i = 0; i < 24u; i++) sh += (uint32_t)hd_cmp_a(big >> i, 255u);
    memset(g_qlut, 0, sizeof(g_qlut));
    for (uint32_t m = 0; m < F_PQ_M; m++) for (uint32_t k = 0; k < 16u; k++) g_qlut[m][k] = (uint8_t)(v[m][k] >> sh);
}
static_assert(F_PQ_M + 2u == PM, "two zero lanes after the 48 subquantisers");
#endif
#ifndef RL
#define RL   4
#endif
/* R's key, for its chunks, sealed slots and update-buffer rows, is drawn inside the enclave by sgx_read_rand at the first
 * ecall_r_init, once per enclave start, as the ORAM keys are (hd_circuit_oram.cpp, hd_coram_init); the source holds none. */
static uint8_t g_rkey[16];
static uint32_t g_rkey_once, g_rkey_set;
struct RCtx { uint8_t *cipher; uint64_t n, nb, chunks; uint32_t bpc, payload, pitch; };
static RCtx g_r[5];
struct alignas(64) RWorker {
    uint8_t buf[64 * RBLK + 64];
    alignas(32) uint8_t lut[PM][16];
    alignas(32) int32_t top[RL][32];
    uint64_t blk0;
    uint32_t slot;
    IppsAES_GCMState *gcm;
};
static RWorker g_rw[8];

#ifdef H3F
static uint32_t g_cver[5][1u << 14];
#endif
static int r_crypt(RWorker &a, const RCtx &r, uint64_t idx, const uint8_t *in, uint8_t *out, bool enc) {
    uint8_t iv[12], tag[16];
    uint32_t v = 0x5e3bb000u + (uint32_t)(&r - g_r);
#ifdef H3F
    uint32_t sl = (uint32_t)(&r - g_r);
    if (idx >= (1u << 14)) return 9;
    if (enc) {
        if (g_cver[sl][idx] == UINT32_MAX) HD_FATAL("h3v_chunk_version");   /* a wrapped version would let an old chunk authenticate */
        g_cver[sl][idx]++;
    }
    uint32_t cv = g_cver[sl][idx], i32 = (uint32_t)idx;
    uint64_t aad[4] = {idx, r.n, r.bpc, cv};
    memcpy(iv, &v, 4); memcpy(iv + 4, &i32, 4); memcpy(iv + 8, &cv, 4);
#else
    uint64_t aad[3] = {idx, r.n, r.bpc};
    memcpy(iv, &v, 4); memcpy(iv + 4, &idx, 8);
#endif
    if (ippsAES_GCMStart(iv, 12, (const uint8_t *)aad, sizeof(aad), a.gcm) != ippStsNoErr) return 1;
    IppStatus rc = enc ? ippsAES_GCMEncrypt(in, out, r.payload, a.gcm) : ippsAES_GCMDecrypt(in, out, r.payload, a.gcm);
    if (rc != ippStsNoErr || ippsAES_GCMGetTag(tag, 16, a.gcm) != ippStsNoErr) return 2;
    if (enc) { memcpy(out + r.payload, tag, 16); return 0; }
    __m128i t = _mm_xor_si128(_mm_loadu_si128((const __m128i *)tag), _mm_loadu_si128((const __m128i *)(in + r.payload)));
    return !_mm_testz_si128(t, t);
}

#ifdef H3F
static int ecall_r_init_a_in(uint32_t slot, uint8_t *host, uint64_t bytes, uint64_t n, uint32_t bpc);
int ecall_r_init(uint32_t slot, uint8_t *host, uint64_t bytes, uint64_t n, uint32_t bpc) {
    FSetupG sg(1u << 2); if (!sg.ok) return 9;
    AControl ac; if (!ac.ok) return 9;
    a_rinit(slot,host,bytes,n,bpc);
    int rc = ecall_r_init_a_in(slot,host,bytes,n,bpc);
    if (rc != 0) HD_FATAL("setup_a_body_failed");
    a_rready(slot); return rc;
}
static int ecall_r_init_a_in(uint32_t slot, uint8_t *host, uint64_t bytes, uint64_t n, uint32_t bpc) {
#else
int ecall_r_init(uint32_t slot, uint8_t *host, uint64_t bytes, uint64_t n, uint32_t bpc) {
#endif
#ifdef H3F
    FSetupG sg_(4u); if (!sg_.ok) return 9;
    if (slot >= 2u || !n || bpc != 64u) return 1;              /* banks 0 and 1 only, and the one geometry whose compaction steps are fixed */
    /* ceil(ceil(n / 32) / bpc), including chunk padding, must fit the lane key. */
    uint64_t nb_ = n / 32u + (n % 32u != 0u);
    uint64_t chunks_ = nb_ / bpc + (nb_ % bpc != 0u);
    if (chunks_ * bpc > (1u << 17)) return 1;
#endif
    if (slot >= 5u || !n || !bpc || bpc > 64u) return 1;
    RCtx &r = g_r[slot];
    r.n = n; r.nb = (n + 31u) / 32u; r.bpc = bpc; r.payload = bpc * RBLK; r.pitch = r.payload + 64u;
    r.chunks = (r.nb + bpc - 1u) / bpc;
    if (bytes < r.chunks * r.pitch || !sgx_is_outside_enclave(host, bytes)) return 2;
    r.cipher = host;
    int sz = 0;
    if (ippsAES_GCMGetSize(&sz) != ippStsNoErr) return 3;
    if (__atomic_exchange_n(&g_rkey_once, 1u, __ATOMIC_SEQ_CST) == 0u) {
        if (sgx_read_rand(g_rkey, 16) != SGX_SUCCESS) HD_FATAL("h3v_rkey_rng");
        __atomic_store_n(&g_rkey_set, 1u, __ATOMIC_SEQ_CST);
    }
    if (!__atomic_load_n(&g_rkey_set, __ATOMIC_SEQ_CST)) return 5;   /* a second caller while the first draws the key */
    for (int t = 0; t < 8; t++) {
        if (!g_rw[t].gcm) g_rw[t].gcm = (IppsAES_GCMState *)malloc(sz);
        if (!g_rw[t].gcm || ippsAES_GCMInit(g_rkey, 16, g_rw[t].gcm, sz) != ippStsNoErr) return 4;
    }
    return 0;
}

int ecall_r_encrypt(uint32_t slot, uint32_t t, uint32_t T, const uint8_t *plain) {
#if defined(H3F) && !defined(F_TEST)
    return 9;
#endif
    if (slot >= 5u || t >= T || T > 8u) return 1;
    const RCtx &r = g_r[slot];
    if (!sgx_is_outside_enclave(plain, r.chunks * r.payload)) return 1;
    RWorker &a = g_rw[t];
    for (uint64_t c = r.chunks * t / T; c < r.chunks * (t + 1) / T; c++) {
        if (r_crypt(a, r, c, plain + c * r.payload, a.buf, true)) return 2;
        memcpy(r.cipher + c * r.pitch, a.buf, r.payload + 16u);
    }
    return 0;
}

static inline void r_insert(int32_t (*top)[32], int k, __m256i v) {
    for (int l = 0; l < RL; l++) {
        __m256i old = _mm256_load_si256((const __m256i *)(top[l] + 8 * k));
        _mm256_store_si256((__m256i *)(top[l] + 8 * k), _mm256_max_epi32(v, old));
        v = _mm256_min_epi32(v, old);
    }
}

/* Worker t of T scans its share of R; records whose entity id is not ent get key -1. */
#ifdef EVAL_K
static int32_t g_rk[8][EVAL_K]; static uint32_t g_ri[8][EVAL_K];
/* Reduce worker t's lanes to its best EVAL_K slots with a public network; same network as the final merge. */
static void r_reduce(uint32_t t, const RCtx &r) {
    RWorker &a = g_rw[t];
    static thread_local int32_t sk[512]; static thread_local uint32_t si[512];
    for (int i = 0; i < 512; i++) { sk[i] = INT32_MIN; si[i] = UINT32_MAX; }
    int p = 0;
    for (int l = 0; l < RL; l++) for (int j = 0; j < 32; j++, p++) {
        int32_t k = a.top[l][j];
        uint64_t id = (a.blk0 + (uint64_t)(k & 0x1ffff)) * 32u + (uint64_t)j;
        int32_t keep = -(int32_t)((k >= 0) & (id < r.n));
#ifdef H3F
        sk[p] = ((int32_t)((((uint32_t)k >> 17) << 17) | ((uint32_t)id & 0x1ffffu)) & keep) | (INT32_MIN & ~keep);   /* (score << 17) | slot */
#else
        sk[p] = ((k >> 17) & keep) | (INT32_MIN & ~keep);
#endif
        si[p] = (uint32_t)((0x80000000ull | id) & (uint32_t)keep) | (UINT32_MAX & (uint32_t)~keep);
    }
    for (int k = 2; k <= 512; k *= 2) for (int j = k / 2; j > 0; j /= 2) for (int i = 0; i < 512; i++) {
        int o = i ^ j; if (o <= i) continue;
        int32_t x = sk[i], z = sk[o]; uint32_t xi = si[i], zi = si[o];
        int32_t sw = -(int32_t)((i & k) ? (x > z) : (x < z));
        sk[i] = (x & ~sw) | (z & sw); sk[o] = (z & ~sw) | (x & sw);
        si[i] = (xi & ~(uint32_t)sw) | (zi & (uint32_t)sw); si[o] = (zi & ~(uint32_t)sw) | (xi & (uint32_t)sw);
    }
    memcpy(g_rk[t], sk, sizeof(g_rk[t])); memcpy(g_ri[t], si, sizeof(g_ri[t]));
}
#endif

#ifdef H3F
static int r_scan_in(uint32_t slot, uint32_t t, uint32_t T, uint32_t ent, uint64_t qseed);
int ecall_r_scan(uint32_t slot, uint32_t t, uint32_t T, uint32_t ent, uint64_t qseed) {
    FQStep st_(2, t); if (!st_.ok) return 9;
    { uint32_t sg_, p_, W_; f_q_args(&ent, &sg_, &p_, &W_, &T); slot = f_live_bank(); }   /* the live chunk bank */
    if (r_scan_in(slot, t, T, ent, qseed)) HD_FATAL("h3u_query_scan_failed");    /* a chunk that does not authenticate ends here */
    return 0;
}
static int r_scan_in(uint32_t slot, uint32_t t, uint32_t T, uint32_t ent, uint64_t qseed) {
#else
int ecall_r_scan(uint32_t slot, uint32_t t, uint32_t T, uint32_t ent, uint64_t qseed) {
#endif
    if (slot >= 5u || t >= T || T > 8u) return 1;
    const RCtx &r = g_r[slot];
    RWorker &a = g_rw[t];
    a.slot = slot;
#ifdef H3F
    (void)qseed;
    static_assert(sizeof(a.lut) == sizeof(g_qlut), "one table");
    memcpy(a.lut, g_qlut, sizeof(g_qlut));               /* the query's own table (e_qlut), not one drawn from the seed */
#else
    uint64_t x = qseed | 1u;
    for (uint32_t m = 0; m < PM; m++) for (int k = 0; k < 16; k += 8) { uint64_t r = bench_xs(&x); memcpy(&a.lut[m][k], &r, 8); }
#endif
    for (int l = 0; l < RL; l++) for (int j = 0; j < 32; j++) a.top[l][j] = -1;
    uint64_t c0 = r.chunks * t / T, c1 = r.chunks * (t + 1) / T;
    a.blk0 = c0 * r.bpc;
    const __m128i nib = _mm_set1_epi8(0x0f);
    const __m256i ev = _mm256_set1_epi32((int)ent), ones = _mm256_set1_epi32(-1);
    uint32_t bad = 0;
    for (uint64_t c = c0; c < c1; c++) {
        bad |= r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false);
        for (uint32_t b = 0; b < r.bpc; b++) {
            const uint8_t *blk = a.buf + (size_t)b * RBLK;
            const uint32_t *ents = (const uint32_t *)(blk + PM * 16u);
            __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0;
            for (uint32_t m = 0; m < PM; m++) {
                __m128i v = _mm_loadu_si128((const __m128i *)(blk + 16 * m));
                __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), nib), _mm_and_si128(v, nib));
                __m256i r = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)a.lut[m])), idx);
                acc0 = _mm256_add_epi16(acc0, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(r)));
                acc1 = _mm256_add_epi16(acc1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(r, 1)));
            }
            __m256i lb = _mm256_set1_epi32((int32_t)((c - c0) * r.bpc + b));
            __m256i s4[4] = {_mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc0)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc0, 1)),
                             _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc1)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc1, 1))};
            for (int k = 0; k < 4; k++) {
                __m256i m = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(ents + 8 * k)), ev);
                __m256i key = _mm256_or_si256(_mm256_slli_epi32(s4[k], 17), lb);
                r_insert(a.top, k, _mm256_or_si256(key, _mm256_andnot_si256(m, ones)));
            }
        }
    }
#ifdef EVAL_K
    r_reduce(t, r);
#endif
    return bad ? 3 : 0;
}

/* ---- the answer: one public 1024-wide bitonic network over every shard's run and every R worker's lanes ---- */
#ifdef H3F
#ifndef EVAL_K
#error "the fetch reads the workers' EVAL_K candidates"
#endif
static_assert(8u * EVAL_K <= 128u && F_K <= 64u, "the shortlist network's 128 inputs and the fetch's 64");
static int32_t g_rsk[64]; static uint32_t g_rsi[64];  /* R's shortlist, rescored by the fetch, read by the merge */
static uint32_t g_e_ans[64];                           /* Test only: the last answer, for ecall_t_ref after the query has closed */
static void f_q_close(uint32_t self);
#endif
#ifdef H3F
static int h3b_merge_in(uint32_t S, uint32_t T, uint32_t olen, uint32_t *ids);
static void f_q_answers(const uint32_t *a, uint32_t n);
int ecall_h3b_merge(uint32_t S, uint32_t T, uint32_t olen, uint32_t *ids) {
    if (olen < F_K || !ids) return 1;                    /* the reply buffer must hold F_K; before the claim. and exist */
    const uint32_t K_ = F_K;                             /* the length is the build's, not the host's */
    FQStep st_(3, 0); if (!st_.ok) return 9;
    static uint32_t a_[1024];
    uint32_t e_, sg_, p_, W_, S_; f_q_args(&e_, &sg_, &p_, &W_, &S_);
    if (h3b_merge_in(S_, S_, K_, a_)) HD_FATAL("h3u_query_merge_failed");
    f_q_answers(a_, K_);
    memcpy(g_e_ans, a_, K_ * 4u);
    memcpy(ids, a_, K_ * 4u);
    f_q_close(1u);                                       /* the merge ends the query; every other step has returned */
    return 0;
}
static int h3b_merge_in(uint32_t S, uint32_t T, uint32_t olen, uint32_t *ids) {
#else
int ecall_h3b_merge(uint32_t S, uint32_t T, uint32_t olen, uint32_t *ids) {
#endif
    if (S > MAXS || T > 8u || olen > 1024u) return 1;
    static int32_t sk[1024];
    static uint32_t si[1024];
    for (int i = 0; i < 1024; i++) { sk[i] = INT32_MIN; si[i] = UINT32_MAX; }
    /* every shard's run part and every R worker's lanes enter the network; a count past its 1,024 inputs is refused, never cut
     * (the configuration refuses any threshold that could reach it, so this is a fault check) */
    uint32_t p = 0, need = 0;
    for (uint32_t q = 0; q < S; q++) need += g_sh[q].cmax;
#if defined(H3F)
    need += F_K;                                         /* R's F_K shortlisted records, rescored by the fetch */
#elif defined(EVAL_K)
    need += T * (uint32_t)EVAL_K;
#else
    need += T * (uint32_t)RL * 32u;
#endif
    if (need > 1024u) HD_FATAL("h3v_merge_over_1024");
    for (uint32_t q = 0; q < S; q++)
        for (uint32_t u = 0; u < g_sh[q].cmax; u++, p++) { sk[p] = g_sh[q].key[u]; si[p] = g_sh[q].gid[u]; }
#if defined(H3F)
    for (uint32_t r = 0; r < F_K; r++, p++) { sk[p] = g_rsk[r]; si[p] = g_rsi[r]; }   /* full-vector keys, as the run's */
#elif defined(EVAL_K)
    for (uint32_t t = 0; t < T; t++) for (int j = 0; j < EVAL_K; j++, p++) { sk[p] = g_rk[t][j]; si[p] = g_ri[t][j]; }
#else
    for (uint32_t t = 0; t < T; t++) for (int l = 0; l < RL; l++) for (int j = 0; j < 32; j++, p++) {
        int32_t k = g_rw[t].top[l][j];
        uint64_t id = (g_rw[t].blk0 + (uint64_t)(k & 0x1ffff)) * 32u + (uint64_t)j;
        int32_t keep = -(int32_t)((k >= 0) & (id < g_r[g_rw[t].slot].n));
        sk[p] = ((k >> 17) & keep) | (INT32_MIN & ~keep);
        si[p] = (uint32_t)((0x80000000ull | id) & (uint32_t)keep) | (UINT32_MAX & (uint32_t)~keep);
    }
#endif
    for (int k = 2; k <= 1024; k *= 2) for (int j = k / 2; j > 0; j /= 2) for (int i = 0; i < 1024; i++) {
        int o = i ^ j; if (o <= i) continue;
        int32_t a = sk[i], z = sk[o]; uint32_t ai = si[i], zi = si[o];
        int32_t sw = -(int32_t)((i & k) ? (a > z) : (a < z));
        sk[i] = (a & ~sw) | (z & sw); sk[o] = (z & ~sw) | (a & sw);
        si[i] = (ai & ~(uint32_t)sw) | (zi & (uint32_t)sw); si[o] = (zi & ~(uint32_t)sw) | (ai & (uint32_t)sw);
    }
    for (uint32_t r = 0; r < olen; r++) ids[r] = si[r];
    return 0;
}

/* ---- the promotion move, the entity directory, and the read of R payloads ---- */

#define PADGID   0xFFFFFFFEu     /* provenance of a padding slot in a new run */
#define DIR_PER  114u            /* directory entries (start, width) per block, after the 8-byte record header */
#define DIR_BLKS 1000u           /* directory blocks: the last DIR_BLKS local blocks of shard 0 (bench region) */

struct ReplaceCtx { uint64_t in; const uint8_t *src; };
static void replace_fn(uint8_t *data, void *v) {
    ReplaceCtx *x = (ReplaceCtx *)v;
    hd_cmov_buf(x->in, data, x->src, HD_DATA_BLOCK_SIZE);
}

/* Move an entity's run from global start so (width w) to sn (width w2 >= w), with sn = so mod S so that the shard and
 * the in-shard position of the i-th record do not change. On each shard: read the old run's cmo blocks through the run
 * map path, then write the new run's cmn blocks through its own map path. New block i of the run carries old record i
 * for i < w and a padding record for w <= i < w2 (the boundary's flush then overwrites padding with R records); a new
 * block outside [sn, sn + w2) keeps its content, chosen by cmov. Record header = new global id, bytes 4..7 = the old
 * global id (provenance, for the check). Counts are public: cmo = ceil(w / S), cmn = ceil(w2 / S). */
int ecall_h3c_move(uint32_t q, uint32_t so, uint32_t w, uint32_t sn, uint32_t w2) {
#if defined(H3F) && !defined(F_TEST)
    return -9;
#endif
    Shard *s = &g_sh[q];
    uint32_t S = s->S, cmo = (w + S - 1u) / S, cmn = (w2 + S - 1u) / S;
    if (!s->ready || cmo == 0 || cmo > cmn || cmn > MAXC || cmn + 2u > s->n[0]) return -2;
    static uint8_t buf[MAXS][MAXC][HD_DATA_BLOCK_SIZE];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t lo = run_start(s, so, cmo);
    run_labels(s, lo, cmo, oldv, newv);
    for (uint32_t u = 0; u < cmo; u++)
        hd_coram_access_labels(&s->o[0], lo + u, 'r', NULL, buf[q][u], oldv[u], newv[u]);
    uint32_t ln = run_start(s, sn, cmn);
    run_labels(s, ln, cmn, oldv, newv);
    uint8_t rec[HD_DATA_BLOCK_SIZE];
    for (uint32_t u = 0; u < cmn; u++) {
        uint32_t g = (ln + u) * S + q, i = g - sn, prov = PADGID;
        memset(rec, 0, sizeof(rec));
        if (u < cmo) {                                   /* u is public; whether old record u is the entity's is not */
            uint64_t from_old = hd_cmp_a(w, i);
            hd_cmov_buf(from_old, rec, buf[q][u], HD_DATA_BLOCK_SIZE);
            uint32_t og; memcpy(&og, buf[q][u], 4);
            hd_cmov_u32(from_old, &prov, og);
        }
        memcpy(rec, &g, 4); memcpy(rec + 4, &prov, 4);
        ReplaceCtx x = {hd_cmp_a(w2, i), rec};
        hd_coram_access_fn(&s->o[0], ln + u, oldv[u], newv[u], replace_fn, &x);
    }
    return 0;
}

/* Check of a moved run, test only (branches on the result): returns the number of wrong records. */
uint32_t ecall_h3c_verify(uint32_t q, uint32_t so, uint32_t w, uint32_t sn, uint32_t w2) {
#if defined(H3F) && !defined(F_TEST)
    return UINT32_MAX;
#endif
    Shard *s = &g_sh[q];
    uint32_t S = s->S, cmn = (w2 + S - 1u) / S, bad = 0;
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t ln = run_start(s, sn, cmn);
    run_labels(s, ln, cmn, oldv, newv);
    uint8_t out[HD_DATA_BLOCK_SIZE];
    for (uint32_t u = 0; u < cmn; u++) {
        uint32_t g = (ln + u) * S + q, i = g - sn, hdr, prov;
        hd_coram_access_labels(&s->o[0], ln + u, 'r', NULL, out, oldv[u], newv[u]);
        memcpy(&hdr, out, 4); memcpy(&prov, out + 4, 4);
        if (hdr != g) bad++;
        else if (i < w && prov != so + i) bad++;
        else if (i >= w && i < w2 && prov != PADGID) bad++;
    }
    return bad;
}

/* Directory: entity e's entry (start, width) is entry e % DIR_PER of directory block e / DIR_PER (mod DIR_BLKS here),
 * held in shard 0's data ORAM. One lookup is a per-id read with an in-block rewrite: the top scan, one access per map
 * level and one data access. The new value replaces the entry; old_out receives the previous one. */
struct DirCtx { uint32_t idx; uint64_t fresh, old; };
static void dir_update(uint8_t *data, void *vctx) {
    DirCtx *x = (DirCtx *)vctx;
    for (uint32_t e = 0; e < DIR_PER; e++) {
        uint64_t v; memcpy(&v, data + 8 + 8 * e, 8);
        uint64_t m = hd_cmp_eq(e, x->idx);
        hd_cmov_u64(m, &x->old, v);
        hd_cmov_u64(m, &v, x->fresh);
        memcpy(data + 8 + 8 * e, &v, 8);
    }
}
uint64_t ecall_h3c_dir(uint32_t ent, uint64_t value) {
#if defined(H3F) && !defined(F_TEST)
    return UINT64_MAX;
#endif
    Shard *s = &g_sh[0];
    if (!s->ready || s->n[0] < DIR_BLKS + 2u) return UINT64_MAX;
    uint32_t L = s->L, b[NOR];
    b[0] = s->n[0] - DIR_BLKS + (ent / DIR_PER) % DIR_BLKS;
    for (uint32_t k = 1; k <= L; k++) b[k] = b[k - 1] / FAN;
    uint32_t oldv[216], newv[216], fresh[1];
    hd_coram_batch_labels(&s->o[L], &b[L], 1, oldv, newv);
    for (uint32_t k = L; k >= 1u; k--) {
        fresh_leaves(fresh, 1, s->o[k - 1].N);
        EntryCtx ec = {b[k - 1] % FAN, fresh[0], 0};
        hd_coram_access_fn(&s->o[k], b[k], oldv[0], newv[0], entry_update, &ec);
        oldv[0] = ec.old; newv[0] = fresh[0];
    }
    DirCtx dc = {ent % DIR_PER, value, 0};
    hd_coram_access_fn(&s->o[0], b[0], oldv[0], newv[0], dir_update, &dc);
    return dc.old;
}

/* R payloads: one Circuit ORAM per R capacity F, F blocks of 921 bytes, its labels in a flat in-enclave array scanned
 * in full. Slot i holds R record i's full record. After the R scan, the K best matching records (fewer matches are
 * padded with random slots) are read by id: one flat scan for K ids and K accesses. */
#define RP_N    3u
#define RP_DMAX 20u
#ifdef H3F
#define RP_MAP  (1u << 17)
#else
#define RP_MAP  ((1u << 20) + (1u << 17) + (1u << 14))
#endif
static HdCoramState g_rp[RP_N];
static uint32_t g_rp_F[RP_N];
static uint8_t  g_rp_stash[RP_N][STASH_CAP * BS] __attribute__((aligned(64)));
static uint8_t  g_rp_path[RP_N][(RP_DMAX + 1) * ZZ * BS] __attribute__((aligned(64)));
static uint8_t  g_rp_hold[RP_N][BS], g_rp_write[RP_N][BS], g_rp_result[RP_N][BS];
static uint8_t  g_rp_nodeenc[RP_N][ZZ * BS + HD_AUTH_OVERHEAD];
static uint32_t g_rp_deep[RP_N][RP_DMAX + 2], g_rp_targ[RP_N][RP_DMAX + 2];
static int32_t  g_rp_deepp[RP_N][RP_DMAX + 2], g_rp_targp[RP_N][RP_DMAX + 2];
static uint32_t g_rp_map[RP_MAP];
static uint32_t g_rp_map_used;
static uint64_t g_rp_mism;

#ifdef H3F
static int ecall_h3c_rpay_alloc_a_in(uint32_t i, uint32_t F, uint8_t *tree, uint64_t bytes);
int ecall_h3c_rpay_alloc(uint32_t i, uint32_t F, uint8_t *tree, uint64_t bytes) {
    FSetupG sg(1u << 2); if (!sg.ok) return -9;
    AControl ac; if (!ac.ok) return -9;
    a_payload(i,F,tree,bytes);
    int rc = ecall_h3c_rpay_alloc_a_in(i,F,tree,bytes);
    if (rc < 0) HD_FATAL("setup_a_body_failed");
    a_payready(); return rc;
}
static int ecall_h3c_rpay_alloc_a_in(uint32_t i, uint32_t F, uint8_t *tree, uint64_t bytes) {
#else
int ecall_h3c_rpay_alloc(uint32_t i, uint32_t F, uint8_t *tree, uint64_t bytes) {
#endif
#ifdef H3F
    FSetupG sg_(4u); if (!sg_.ok) return -9;
#endif
    if (i >= RP_N || F < 2u) return -1;
    uint32_t D = dpos(F);
    uint64_t nodes = (2ull << D) - 1u;
    if (D > RP_DMAX || bytes < nodes * (ZZ * BS + HD_AUTH_OVERHEAD) || !sgx_is_outside_enclave(tree, bytes)) return -2;
    if (g_ver_used + nodes > VER_POOL || g_rp_map_used + F > RP_MAP) return -3;
    HdCoramState *st = &g_rp[i];
    memset(st, 0, sizeof(*st));
    st->N = 1u << D; st->Z = ZZ; st->data_size = HD_DATA_BLOCK_SIZE; st->stash_cap = STASH_CAP;
    st->stash = g_rp_stash[i]; st->tree_storage = tree; st->merkle_storage = NULL;
    st->deepest = g_rp_deep[i]; st->target = g_rp_targ[i]; st->deepest_pos = g_rp_deepp[i]; st->target_pos = g_rp_targp[i];
    st->path_buf = g_rp_path[i]; st->hold_block = g_rp_hold[i]; st->write_block = g_rp_write[i];
    st->result_block = g_rp_result[i]; st->node_enc_buf = g_rp_nodeenc[i];
    st->versions = &g_ver[g_ver_used]; g_ver_used += nodes;
    hd_coram_init(st);
    st->tree_id = (uint16_t)(0xD000u | i);
    st->posmap = &g_rp_map[g_rp_map_used]; g_rp_map_used += F; st->posmap_n = F;
    g_rp_F[i] = F;
    hd_coram_fill_dummy(st);
    uint8_t rec[HD_DATA_BLOCK_SIZE];
    for (uint32_t k = 0; k < F; k++) {
        make_record(0x40000000u | k, rec);
        st->posmap[k] = hd_coram_bulk_place(st, k, rec);
    }
    return (int)hd_coram_stash_count(st);
}

/* The K best R records of the last scan of R context rslot by T workers, read from payload ORAM i. */
int ecall_h3c_rfetch(uint32_t i, uint32_t rslot, uint32_t T, uint32_t K) {
#if defined(H3F) && !defined(F_TEST)
    return -9;
#endif
    if (i >= RP_N || rslot >= 5u || T == 0 || T > 8u || K == 0 || K > 213u || g_rp_F[i] < g_r[rslot].n) return -1;
    static int32_t sk[1024];
    static uint32_t si[1024];
    for (int x = 0; x < 1024; x++) { sk[x] = -1; si[x] = 0; }
    uint32_t p = 0;
    for (uint32_t t = 0; t < T; t++) for (int l = 0; l < RL; l++) for (int j = 0; j < 32; j++, p++) {
        int32_t k = g_rw[t].top[l][j];
        uint64_t id = (g_rw[t].blk0 + (uint64_t)(k & 0x1ffff)) * 32u + (uint64_t)j;
        int32_t keep = -(int32_t)((k >= 0) & (id < g_r[rslot].n));
        sk[p] = ((k >> 17) & keep) | ~keep;
        si[p] = (uint32_t)id & (uint32_t)keep;
    }
    for (int k = 2; k <= 1024; k *= 2) for (int j = k / 2; j > 0; j /= 2) for (int x = 0; x < 1024; x++) {
        int o = x ^ j; if (o <= x) continue;
        int32_t a = sk[x], z = sk[o]; uint32_t ai = si[x], zi = si[o];
        int32_t sw = -(int32_t)((x & k) ? (a > z) : (a < z));
        sk[x] = (a & ~sw) | (z & sw); sk[o] = (z & ~sw) | (a & sw);
        si[x] = (ai & ~(uint32_t)sw) | (zi & (uint32_t)sw); si[o] = (zi & ~(uint32_t)sw) | (ai & (uint32_t)sw);
    }
    uint32_t ids[213], rnd[213], oldv[216], newv[216];
    if (sgx_read_rand((uint8_t *)rnd, K * 4u) != SGX_SUCCESS) HD_FATAL("h3c_rfetch_rng");
    for (uint32_t r = 0; r < K; r++) {
        ids[r] = rnd[r] % g_rp_F[i];                     /* F is public */
        hd_cmov_u32(hd_cmp_ge(sk[r], 0), &ids[r], si[r]);
    }
    hd_coram_batch_labels(&g_rp[i], ids, K, oldv, newv);
    uint8_t out[HD_DATA_BLOCK_SIZE];
    uint64_t mism = 0;
    for (uint32_t r = 0; r < K; r++) {
        uint32_t got;
        hd_coram_access_labels(&g_rp[i], ids[r], 'r', NULL, out, oldv[r], newv[r]);
        memcpy(&got, out, 4);
        mism |= (uint64_t)(got ^ (0x40000000u | ids[r]));
    }
    g_rp_mism |= mism;
    return 0;
}
uint64_t ecall_h3c_rp_mism(void) {
#if defined(H3F) && !defined(F_TEST)
    return UINT64_MAX;
#endif
    return g_rp_mism;
}

/* ---- a physical run of p <= W blocks; W accesses per query, p real and W - p dummy ---- */

/* On shard q the entity's p physical blocks [sg, sg + p) are the first p_q blocks of its local run; the shard makes
 * cmax = ceil(W / S) accesses (public). Access u is real if u < p_q, else a d3j dummy access: block id HD_DUMMY_ID at
 * a fresh random leaf. The id and both leaves are chosen by cmov, so both kinds run the same code. */
static char g_tk = 0; static uint32_t g_tu = 0;
void ecall_tamper_arm(char kind, uint32_t u) {
#if defined(H3F) && !defined(F_TEST)
    return;
#endif
    g_tk = kind; g_tu = u;
}

#ifdef H3F
static int h3d_entity_in(uint32_t q, uint32_t sg, uint32_t p, uint32_t W, uint32_t ent);
int ecall_h3d_entity(uint32_t q, uint32_t sg, uint32_t p, uint32_t W) {
    FQStep st_(1, q); if (!st_.ok) return -9;
    uint32_t e_, S_; f_q_args(&e_, &sg, &p, &W, &S_);
    if (h3d_entity_in(q, sg, p, W, e_) || g_sh[q].mism) HD_FATAL("h3u_query_read_failed");   /* a block not the one expected also aborts */
    return 0;
}
static int h3d_entity_in(uint32_t q, uint32_t sg, uint32_t p, uint32_t W, uint32_t ent) {
#else
int ecall_h3d_entity(uint32_t q, uint32_t sg, uint32_t p, uint32_t W) {
#endif
    Shard *s = &g_sh[q];
    if (!s->ready) return -1;
    uint32_t S = s->S, cmax = (W + S - 1u) / S;
    if (cmax == 0 || cmax > MAXC || cmax > FAN || cmax + 2u > s->n[0]) return -2;
    s->cmax = cmax;
    uint32_t r = mod_s(sg, S), delta = mod_s(q + S - r, S);
    uint32_t pq = 0;                                     /* blocks of [sg, sg + p) on this shard: g = sg + delta + S k */
    hd_cmov_u32(hd_cmp_a(p, delta), &pq, div_s(p - delta + S - 1u, S));
    uint32_t lo0 = run_start(s, sg, cmax);
    alignas(32) uint32_t oldv[MAXC], newv[MAXC], rnd[MAXC];
    run_labels_p(s, lo0, cmax, pq, oldv, newv);
    fresh_leaves(rnd, cmax, s->o[0].N);
    uint8_t out[HD_DATA_BLOCK_SIZE];
    uint64_t mism = 0;
    for (uint32_t u = 0; u < cmax; u++) {
        uint32_t local = lo0 + u, g = local * S + q, id = HD_DUMMY_ID, ol = rnd[u], nl = rnd[u], got;
        uint64_t real = hd_cmp_a(pq, u);
        hd_cmov_u32(real, &id, local);
        hd_cmov_u32(real, &ol, oldv[u]);
        hd_cmov_u32(real, &nl, newv[u]);
        memset(out, 0, sizeof(out));
        hd_coram_access_labels(&s->o[0], id, 'r', NULL, out, ol, nl);
        memcpy(&got, out, 4);
        mism |= (uint64_t)((got ^ g) & (uint32_t)(0u - (uint32_t)real));
        int32_t sc = score_record(out);
        uint64_t mine = real & hd_cmp_a(p, g - sg);
        uint32_t gid = g;
#if defined(H3F)
        /* a record ranks only if it is the queried entity's and not deleted, so a tombstone or an empty slot of the run
         * ranks as padding, with no id; the entity stamp is bytes 8..11, the tombstone mark bytes 16..19, chosen by cmov */
        { uint32_t re, rm; memcpy(&re, out + 8, 4); memcpy(&rm, out + 16, 4);
          mine &= hd_cmp_eq(re, ent) & hd_cmp_ne(rm, 0x544F4D42u); }
        gid = UINT32_MAX;
        hd_cmov_u32(mine, &gid, g);
#endif
        int32_t key = INT32_MIN;
        hd_cmov_u32(mine, (uint32_t *)&key, (uint32_t)sc);
        s->key[u] = key; s->gid[u] = gid;
    }
    s->mism |= mism;
    return 0;
}

/* Oblivious bitonic sort of n = 2^k 16-byte items (key, value) inside the enclave: the gather of R records into moved
 * runs at a boundary sorts R plus the moved-entity table by entity, then by destination. Returns a checksum. */
uint64_t ecall_h3d_sort(uint32_t logn, uint64_t seed) {
#if defined(H3F) && !defined(F_TEST)
    return UINT64_MAX;
#endif
#ifdef H3B_TRACE
    (void)logn; (void)seed;
    return 0;                                            /* the trace build has no room in the EPC for the buffers */
#else
    if (logn < 2 || logn > 20) return 0;
    uint32_t n = 1u << logn;
#ifdef H3F
    return 0;
#endif
    static uint64_t key[1u << 20], val[1u << 20];
    uint64_t x = seed | 1u;
    for (uint32_t i = 0; i < n; i++) { key[i] = bench_xs(&x); val[i] = i; }
    for (uint32_t k = 2; k <= n; k <<= 1) for (uint32_t j = k >> 1; j > 0; j >>= 1) for (uint32_t i = 0; i < n; i++) {
        uint32_t o = i ^ j;
        if (o <= i) continue;                            /* public: depends on indices only */
        uint64_t a = key[i], b = key[o], va = val[i], vb = val[o];
        uint64_t up = (i & k) == 0;
        uint64_t sw = (uint64_t)0 - ((up & (a > b)) | ((up ^ 1) & (a < b)));
        key[i] = (a & ~sw) | (b & sw); key[o] = (b & ~sw) | (a & sw);
        val[i] = (va & ~sw) | (vb & sw); val[o] = (vb & ~sw) | (va & sw);
    }
    uint64_t bad = 0;
    for (uint32_t i = 1; i < n; i++) bad += key[i - 1] > key[i];
    return bad ? UINT64_MAX : key[n / 2] ^ val[n / 3];
#endif
}

/* ---- host-trace capture (H3B_TRACE builds only) ---- */
#ifdef H3B_TRACE
#ifndef TRACE_CAP
#define TRACE_CAP (1u << 22)
#endif
static uint64_t g_trace[TRACE_CAP];
static volatile uint32_t g_trace_n, g_trace_on;
void h3b_trace(uint16_t tree, uint32_t node, uint32_t rw) {
    if (!g_trace_on) return;
    uint32_t i = __atomic_fetch_add(&g_trace_n, 1u, __ATOMIC_RELAXED);
    if (i < TRACE_CAP) g_trace[i] = ((uint64_t)tree << 40) | ((uint64_t)rw << 32) | node;
}
#endif
uint32_t ecall_h3b_trace(uint32_t on, uint64_t *out, uint32_t cap) {
#ifdef H3B_TRACE
    /* a trace past the buffer or the caller's room is refused (UINT32_MAX, which the app reads as full), never cut; the host's
     * pointer must lie outside the enclave */
    uint32_t n = g_trace_n;
    if (n > TRACE_CAP || (out && (n > cap || !sgx_is_outside_enclave(out, (size_t)n * 8u)))) { g_trace_n = 0; g_trace_on = on; return UINT32_MAX; }
    if (out) memcpy(out, g_trace, (size_t)n * 8u);
    g_trace_n = 0; g_trace_on = on;
    return n;
#else
    (void)on; (void)out; (void)cap;
    return 0;
#endif
}

/* Eval A1v: the scan arm's decrypt and LUT, with no entity lane and a branching top 100. Not oblivious. */
int ecall_a1v_plain(uint32_t slot, uint32_t t, uint32_t T, uint64_t qseed) {
#if defined(H3F) && !defined(F_TEST)
    return 9;
#endif
    if (slot >= 5u || t >= T || T > 8u) return 1;
    const RCtx &r = g_r[slot];
    RWorker &a = g_rw[t];
    uint64_t x = qseed | 1u;
    for (uint32_t m = 0; m < PM; m++) for (int k = 0; k < 16; k += 8) { uint64_t v = bench_xs(&x); memcpy(&a.lut[m][k], &v, 8); }
#ifdef T_LME
    if (g_lme_query_set) memcpy(a.lut, g_lme_lut, sizeof(g_lme_lut));
#endif
    int32_t top[100]; uint32_t mp = 0; int32_t mv = -1;
    for (int i = 0; i < 100; i++) top[i] = -1;
    uint64_t c0 = r.chunks * t / T, c1 = r.chunks * (t + 1) / T;
    const __m128i nib = _mm_set1_epi8(0x0f);
    uint32_t bad = 0;
    for (uint64_t c = c0; c < c1; c++) {
        bad |= r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false);
        for (uint32_t b = 0; b < r.bpc; b++) {
            const uint8_t *blk = a.buf + (size_t)b * RBLK;
            __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0;
            for (uint32_t m = 0; m < PM; m++) {
                __m128i v = _mm_loadu_si128((const __m128i *)(blk + 16 * m));
                __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), nib), _mm_and_si128(v, nib));
                __m256i s = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)a.lut[m])), idx);
                acc0 = _mm256_add_epi16(acc0, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s)));
                acc1 = _mm256_add_epi16(acc1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s, 1)));
            }
            __m256i th = _mm256_set1_epi16((short)mv);
            if (_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpgt_epi16(acc0, th), _mm256_cmpgt_epi16(acc1, th)))) {
                alignas(32) int16_t sc[32];
                _mm256_store_si256((__m256i *)sc, acc0); _mm256_store_si256((__m256i *)(sc + 16), acc1);
                for (int k = 0; k < 32; k++) if (sc[k] > mv) {
                    top[mp] = sc[k]; mv = top[0]; mp = 0;
                    for (int i = 1; i < 100; i++) if (top[i] < mv) { mv = top[i]; mp = (uint32_t)i; }   /* clamp-ok: a minimum search over the kept 100, not a clamp (A1v bench path, refused without F_TEST) */
                }
            }
        }
    }
    return bad ? 3 : 0;
}

/* Evaluation: W records at a known position, decrypted one by one and scored, best kept with a branch. Leaks everything. */
int ecall_a6_read(uint32_t slot, uint32_t sg, uint32_t W) {
#if defined(H3F) && !defined(F_TEST)
    return 9;
#endif
    if (slot >= 5u) return 1;
    const RCtx &r = g_r[slot];
    RWorker &a = g_rw[0];
    int32_t best = INT32_MIN; uint32_t bad = 0;
    for (uint32_t i = 0; i < W; i++) {
        uint64_t c = (uint64_t)sg + i;
        if (c >= r.chunks) return 2;
        bad |= r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false);
        int32_t s = score_record(a.buf);
        if (s > best) best = s;
    }
    return bad ? 3 : (best == INT32_MIN ? 4 : 0);
}

/* Eval: the update's own part. A record is 921 bytes, the ORAM block; a buffer row is (entity, cohort, size, sequence), 32 bytes. */
#define U_REC 921u
#define U_ROW 32u
#define U_KEEP(m) (m)
static int u_seal(IppsAES_GCMState *g, uint32_t dom, uint64_t idx, const uint8_t *in, uint32_t len, uint8_t *out) {
    uint8_t iv[12], tag[16];
    memcpy(iv, &dom, 4); memcpy(iv + 4, &idx, 8);
    alignas(16) uint8_t c[U_REC];
    if (ippsAES_GCMStart(iv, 12, NULL, 0, g) != ippStsNoErr || ippsAES_GCMEncrypt(in, c, (int)len, g) != ippStsNoErr ||
        ippsAES_GCMGetTag(tag, 16, g) != ippStsNoErr) return 1;
    memcpy(out, c, len); memcpy(out + len, tag, 16);
    return 0;
}
static int u_open(IppsAES_GCMState *g, uint32_t dom, uint64_t idx, const uint8_t *in, uint32_t len, uint8_t *out) {
    uint8_t iv[12], tag[16];
    memcpy(iv, &dom, 4); memcpy(iv + 4, &idx, 8);
    if (ippsAES_GCMStart(iv, 12, NULL, 0, g) != ippStsNoErr || ippsAES_GCMDecrypt(in, out, (int)len, g) != ippStsNoErr ||
        ippsAES_GCMGetTag(tag, 16, g) != ippStsNoErr) return 1;
    return memcmp(tag, in + len, 16) != 0;
}
static void u_fill(uint8_t *rec, uint64_t seed) {
    uint64_t x = seed | 1u;
    memset(rec, 0, HD_DATA_BLOCK_SIZE);
    for (uint32_t k = 0; k + 8 <= HD_DATA_BLOCK_SIZE; k += 8) { uint64_t v = bench_xs(&x); memcpy(rec + k, &v, 8); }
    rec_seal_code(rec);
}

/* Shard q's part of the one-block write: every shard makes the access, and only the shard holding sg writes, if in_run. */
int ecall_u_oram(uint32_t q, uint32_t sg, uint32_t in_run, uint64_t seed) {
#if defined(H3F) && !defined(F_TEST)
    return 9;
#endif
    Shard *s = &g_sh[q];
    if (!s->ready) return -1;
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t lo = run_start(s, sg, 1u), g = lo * s->S + q;
    run_labels(s, lo, 1u, oldv, newv);
    uint8_t rec[HD_DATA_BLOCK_SIZE];
    u_fill(rec, seed);
    memcpy(rec, &g, 4);
    ReplaceCtx x = {U_KEEP(hd_cmp_a(in_run, 0u) & hd_cmp_eq(g, sg)), rec};
    hd_coram_access_fn(&s->o[0], lo, oldv[0], newv[0], replace_fn, &x);
    return 0;
}

/* R's next slot: the chunk holding its code and entity lanes, rewritten, a masked write, then the slot's full record and
 * the buffer row, each sealed at its public position. The slot's lanes change only when the record went to R. */
int ecall_u_r(uint32_t rslot, uint64_t pos, uint32_t ent, uint32_t in_run, uint64_t seed, uint8_t *recs, uint8_t *rows, uint32_t N) {
#if defined(H3F) && !defined(F_TEST)
    return 9;
#endif
    if (rslot >= 5u || !N) return 1;
    const RCtx &r = g_r[rslot];
    RWorker &a = g_rw[0];
    uint64_t slot = pos % r.n, blk = slot / 32u, c = blk / r.bpc;
    uint32_t j = (uint32_t)(slot % 32u);
    if (r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false)) return 2;
    uint8_t *b = a.buf + (blk % r.bpc) * RBLK;
    uint64_t in_r = U_KEEP(hd_cmp_eq(in_run, 0u));
    uint8_t rec[HD_DATA_BLOCK_SIZE];
    u_fill(rec, seed);
    for (uint32_t m = 0; m < PM; m++) {
        uint8_t *p = b + 16u * m + (j % 16u);
        uint32_t cur = *p, sh = j < 16u ? 0u : 4u, nw = (cur & ~(0x0fu << sh)) | ((uint32_t)rec_lane_nibble(rec, m) << sh);
        hd_cmov_u32(in_r, &cur, nw);
        *p = (uint8_t)cur;
    }
    uint32_t e; memcpy(&e, b + 800u + 4u * j, 4);
    hd_cmov_u32(in_r, &e, ent);
    memcpy(b + 800u + 4u * j, &e, 4);
    static uint8_t ct[64u * RBLK + 64u];
    if (r_crypt(a, r, c, a.buf, ct, true)) return 3;
    memcpy(r.cipher + c * r.pitch, ct, r.payload + 16u);
    uint8_t full[U_REC];
    memcpy(full, rec, U_REC);
    if (u_seal(a.gcm, 0x5e3bc000u, slot, full, U_REC, recs + slot * (U_REC + 16u))) return 4;
    uint8_t row[U_ROW]; memset(row, 0, sizeof(row));
    memcpy(row, &ent, 4); memcpy(row + 8, &pos, 8);
    if (u_seal(a.gcm, 0x5e3bd000u, pos % N, row, U_ROW, rows + (pos % N) * (U_ROW + 16u))) return 5;
    return 0;
}

/* Test only: reads back one real and one dummy write of each kind, and the directory. Returns the number of wrong results. */
uint32_t ecall_u_check(uint32_t S, uint32_t rslot, uint8_t *recs, uint8_t *rows, uint32_t N) {
#if defined(H3F) && !defined(F_TEST)
    return UINT32_MAX;
#endif
    uint32_t bad = 0, sg = 1000u * S + 1u % S, q = sg % S;
    uint8_t out[HD_DATA_BLOCK_SIZE], want[HD_DATA_BLOCK_SIZE];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    auto rd = [&](void) { Shard *s = &g_sh[q]; uint32_t lo = run_start(s, sg, 1u); run_labels(s, lo, 1u, oldv, newv);
                          hd_coram_access_labels(&s->o[0], lo, 'r', NULL, out, oldv[0], newv[0]); };
    for (uint32_t i = 0; i < S; i++) if (ecall_u_oram(i, sg, 1u, 77u)) bad++;
    rd();
    u_fill(want, 77u);
    if (memcmp(out + 8, want + 8, HD_DATA_BLOCK_SIZE - 8u)) bad++;
    memcpy(want, out, HD_DATA_BLOCK_SIZE);
    for (uint32_t i = 0; i < S; i++) if (ecall_u_oram(i, sg, 0u, 88u)) bad++;
    rd();
    if (memcmp(out, want, HD_DATA_BLOCK_SIZE)) bad++;
    const RCtx &r = g_r[rslot];
    RWorker &a = g_rw[0];
    uint64_t pos = 37u, blk = pos / 32u, c = blk / r.bpc;
    uint32_t j = (uint32_t)(pos % 32u), e = 0;
    if (ecall_u_r(rslot, pos, 0x1234567u, 0u, 99u, recs, rows, N)) bad++;
    if (r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false)) bad++;
    memcpy(&e, a.buf + (blk % r.bpc) * RBLK + 800u + 4u * j, 4);
    if (e != 0x1234567u) bad++;
    uint8_t rec[U_REC];
    u_fill(want, 99u);
    if (u_open(a.gcm, 0x5e3bc000u, pos, recs + pos * (U_REC + 16u), U_REC, rec) || memcmp(rec, want, U_REC)) bad++;
    uint8_t row[U_ROW];
    if (u_open(a.gcm, 0x5e3bd000u, pos, rows + pos * (U_ROW + 16u), U_ROW, row) || memcmp(row, &e, 4)) bad++;
    if (ecall_u_r(rslot, pos, 0x7654321u, 1u, 99u, recs, rows, N)) bad++;
    if (r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false)) bad++;
    memcpy(&e, a.buf + (blk % r.bpc) * RBLK + 800u + 4u * j, 4);
    if (e != 0x1234567u) bad++;
    ecall_h3c_dir(5u, 1111u);
    if (ecall_h3c_dir(5u, 2222u) != 1111u) bad++;
    return bad;
}

/* Eval A0c: first tier on shard q. W blocks of 36 codes of 25 bytes, every code scored, oblivious top r kept. */
int ecall_a0c_first(uint32_t q, uint32_t sg, uint32_t W, uint32_t r, uint64_t seed) {
#if defined(H3F) && !defined(F_TEST)
    return 9;
#endif
    Shard *s = &g_sh[q];
    uint32_t S = s->S, cmax = (W + S - 1u) / S;
    if (!s->ready || cmax == 0 || cmax > MAXC || cmax + 2u > s->n[0] || r == 0 || r > MAXC) return -2;
    s->cmax = cmax;
    uint32_t lo0 = run_start(s, sg, cmax);
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    run_labels(s, lo0, cmax, oldv, newv);
    static thread_local uint8_t lut[PM][16];
    uint64_t x = seed | 1u;
    for (uint32_t m = 0; m < PM; m++) for (int k = 0; k < 16; k += 8) { uint64_t v = bench_xs(&x); memcpy(&lut[m][k], &v, 8); }
#ifdef T_LME
    if (g_lme_query_set) memcpy(lut, g_lme_lut, sizeof(g_lme_lut));
#endif
    static thread_local uint32_t top[MAXC], tid[MAXC];
    for (uint32_t i = 0; i < r; i++) { top[i] = 0; tid[i] = UINT32_MAX; }
    uint8_t out[HD_DATA_BLOCK_SIZE];
    for (uint32_t u = 0; u < cmax; u++) {
        uint32_t local = lo0 + u, g = local * S + q;
        hd_coram_access_labels(&s->o[0], local, 'r', NULL, out, oldv[u], newv[u]);
        for (uint32_t c = 0; c < 36u; c++) {
            const uint8_t *code = out + 8u + 25u * c;
            uint32_t sc = 0, id = g * 36u + c;
            for (uint32_t m = 0; m < 25u; m++) sc += lut[2u * m][code[m] & 15u] + (uint32_t)lut[2u * m + 1u][code[m] >> 4];
            for (uint32_t i = 0; i < r; i++) {
                uint64_t gt = hd_cmp_a(sc, top[i]);
                uint32_t ot = top[i], oi = tid[i];
                hd_cmov_u32(gt, &top[i], sc); hd_cmov_u32(gt, &tid[i], id);
                hd_cmov_u32(gt, &sc, ot); hd_cmov_u32(gt, &id, oi);
            }
        }
        s->key[u] = (int32_t)top[u % r]; s->gid[u] = g;
    }
    return 0;
}

/* ---- H3F adapters: h3f.inc on the real ORAM and cipher ---- */
#ifdef H3F
#define F_NOENT 0xFFFFFFFFu
static uint32_t g_f_F;
#if defined(F_VERIFY_FAULTS) && F_VERIFY_FAULTS
#define F_DBG(...) do { char msg[256]; snprintf(msg, sizeof(msg), __VA_ARGS__); ocall_print_string(msg); } while (0)
#else
#define F_DBG(...) ((void)0)
#endif
#define F_WALKFATAL HD_FATAL("h3f_walk_count")
#ifdef H3B_TRACE
#define F_TR(a, b, c) h3b_trace((uint16_t)(a), (uint32_t)(b), (uint32_t)(c))
#else
#define F_TR(a, b, c) ((void)0)
#endif
#define FPH(x) ocall_f_phase((int)(x))
typedef void (*FFn)(uint8_t *, void *);
static void f_block(uint32_t local, FFn fn, void *ctx) {
    Shard *s = &g_sh[0];
    uint32_t L = s->L, b[NOR];
    b[0] = local;
    for (uint32_t k = 1; k <= L; k++) b[k] = b[k - 1] / FAN;
    uint32_t oldv[216], newv[216], fresh[1];
    hd_coram_batch_labels(&s->o[L], &b[L], 1, oldv, newv);
    for (uint32_t k = L; k >= 1u; k--) {
        fresh_leaves(fresh, 1, s->o[k - 1].N);
        EntryCtx ec = {b[k - 1] % FAN, fresh[0], 0};
        hd_coram_access_fn(&s->o[k], b[k], oldv[0], newv[0], entry_update, &ec);
        oldv[0] = ec.old; newv[0] = fresh[0];
    }
    hd_coram_access_fn(&s->o[0], b[0], oldv[0], newv[0], fn, ctx);
}
static void f_write_one(uint32_t q, uint32_t target, uint64_t in_run, const uint8_t *rec) {
    Shard *s = &g_sh[q];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t lo = run_start(s, target, 1u), g = lo * s->S + q;
    run_labels(s, lo, 1u, oldv, newv);
    uint8_t r[HD_DATA_BLOCK_SIZE];
    memcpy(r, rec, HD_DATA_BLOCK_SIZE);
    memcpy(r, &g, 4);
    ReplaceCtx x = {in_run & hd_cmp_eq(g, target), r};
    hd_coram_access_fn(&s->o[0], lo, oldv[0], newv[0], replace_fn, &x);
}
static void f_read_one(uint32_t target, uint8_t *out) {
    uint32_t q = mod_s(target, g_sh[0].S);
    Shard *s = &g_sh[q];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t lo = run_start(s, target, 1u);
    run_labels(s, lo, 1u, oldv, newv);
    hd_coram_access_labels(&s->o[0], lo, 'r', NULL, out, oldv[0], newv[0]);
}
static void f_run_read(uint32_t q, uint32_t so, uint32_t cmo, uint32_t u0, uint32_t co, uint8_t (*buf)[HD_DATA_BLOCK_SIZE]) {
    Shard *s = &g_sh[q];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t lo = run_start(s, so, cmo) + u0;
    run_labels(s, lo, co, oldv, newv);
    for (uint32_t u = 0; u < co; u++) hd_coram_access_labels(&s->o[0], lo + u, 'r', NULL, buf[u], oldv[u], newv[u]);
}
static uint32_t g_wl[MAXS], g_wo[MAXS][MAXC], g_wn[MAXS][MAXC];
static void f_wbegin(uint32_t q, uint32_t sn, uint32_t cmn, uint32_t u0, uint32_t cn) {
    Shard *s = &g_sh[q];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    g_wl[q] = run_start(s, sn, cmn) + u0;
    run_labels(s, g_wl[q], cn, oldv, newv);
    memcpy(g_wo[q], oldv, cn * 4u); memcpy(g_wn[q], newv, cn * 4u);
}
static uint32_t f_wgid(uint32_t q, uint32_t u) { return (g_wl[q] + u) * g_sh[q].S + q; }
static void f_wone(uint32_t q, uint32_t u, uint64_t keep, const uint8_t *rec) {
    ReplaceCtx x = {keep, rec};
    hd_coram_access_fn(&g_sh[q].o[0], g_wl[q] + u, g_wo[q][u], g_wn[q][u], replace_fn, &x);
}
static int f_seal_rec(uint32_t dom, uint32_t idx, uint32_t ver, const uint8_t *in, uint32_t len, uint8_t *out) {
    IppsAES_GCMState *g = g_rw[0].gcm;
    uint8_t iv[12], tag[16];
    memcpy(iv, &dom, 4); memcpy(iv + 4, &idx, 4); memcpy(iv + 8, &ver, 4);
    alignas(16) uint8_t c[HD_DATA_BLOCK_SIZE];
    if (ippsAES_GCMStart(iv, 12, NULL, 0, g) != ippStsNoErr || ippsAES_GCMEncrypt(in, c, (int)len, g) != ippStsNoErr ||
        ippsAES_GCMGetTag(tag, 16, g) != ippStsNoErr) return 1;
    memcpy(out, c, len); memcpy(out + len, tag, 16);
    return 0;
}
static int f_open_rec(uint32_t dom, uint32_t idx, uint32_t ver, const uint8_t *in, uint32_t len, uint8_t *out) {
    IppsAES_GCMState *g = g_rw[0].gcm;
    uint8_t iv[12], tag[16];
    memcpy(iv, &dom, 4); memcpy(iv + 4, &idx, 4); memcpy(iv + 8, &ver, 4);
    if (ippsAES_GCMStart(iv, 12, NULL, 0, g) != ippStsNoErr || ippsAES_GCMDecrypt(in, out, (int)len, g) != ippStsNoErr ||
        ippsAES_GCMGetTag(tag, 16, g) != ippStsNoErr) return 1;
    return memcmp(tag, in + len, 16) != 0;
}
static void f_fill(uint8_t *rec, uint64_t seed) {
    uint64_t x = seed | 1u;
    memset(rec, 0, HD_DATA_BLOCK_SIZE);
    for (uint32_t k = 0; k + 8 <= HD_DATA_BLOCK_SIZE; k += 8) { uint64_t v = bench_xs(&x); memcpy(rec + k, &v, 8); }
    rec_seal_code(rec);
}
/* R's payload ORAM (as before): one block per payload id, its F labels flat in the enclave and scanned in full. */
static void f_pay_write(uint32_t pid, uint64_t in, const uint8_t *rec) {
    uint32_t o[1], n[1];
    hd_coram_batch_labels(&g_rp[0], &pid, 1, o, n);
    ReplaceCtx x = {in, rec};
    hd_coram_access_fn(&g_rp[0], pid, o[0], n[0], replace_fn, &x);
}
static void f_pay_read(uint32_t pid, uint8_t *out) {
    uint32_t o[1], n[1];
    hd_coram_batch_labels(&g_rp[0], &pid, 1, o, n);
    hd_coram_access_labels(&g_rp[0], pid, 'r', NULL, out, o[0], n[0]);
}
static uint8_t g_ct[8][64u * RBLK + 64u];
static void f_chunk_get(RWorker &a, const RCtx &r, uint64_t c) {
    F_TR(0xE003u, c, 0);
    if (r_crypt(a, r, c, r.cipher + c * r.pitch, a.buf, false)) HD_FATAL("h3f_chunk_auth");
}
static void f_chunk_put(RWorker &a, const RCtx &r, uint64_t c, uint32_t t) {
    F_TR(0xE003u, c, 1);
    if (r_crypt(a, r, c, a.buf, g_ct[t], true)) HD_FATAL("h3f_chunk_seal");
    memcpy(r.cipher + c * r.pitch, g_ct[t], r.payload + 16u);
}
/* both chunk banks set up, of R's slots and 64 blocks per chunk, in host memory that does not overlap. */
static bool f_banks_ready(void) {
    const RCtx &a = g_r[0], &b = g_r[1];
    if (!a.cipher || !b.cipher || a.n != g_f_F || b.n != g_f_F || a.bpc != 64u || b.bpc != 64u || a.chunks != b.chunks) return false;
    uint64_t pa = (uint64_t)(uintptr_t)a.cipher, pb = (uint64_t)(uintptr_t)b.cipher, la = a.chunks * a.pitch, lb = b.chunks * b.pitch;
    return pa + la <= pb || pb + lb <= pa;
}
static uint32_t f_lanes_per_chunk(void) { return 32u * g_r[0].bpc; }
/* R's next slot in the lanes: the chunk rewritten, with a masked write of the code and the entity. in the live bank. */
static void f_lane_write(uint32_t slot, const uint8_t *rec, uint32_t ent, uint64_t in_r) {
    const RCtx &r = g_r[f_live_bank()]; RWorker &a = g_rw[0];
    uint64_t blk = slot / 32u, c = blk / r.bpc;
    uint32_t j = slot % 32u;
    f_chunk_get(a, r, c);
    uint8_t *b = a.buf + (blk % r.bpc) * RBLK;
    for (uint32_t m = 0; m < PM; m++) {
        uint8_t *p = b + 16u * m + (j % 16u);
        uint32_t cur = *p, sh = j < 16u ? 0u : 4u, nw = (cur & ~(0x0fu << sh)) | ((uint32_t)rec_lane_nibble(rec, m) << sh);
        hd_cmov_u32(in_r, &cur, nw);
        *p = (uint8_t)cur;
    }
    uint32_t e; memcpy(&e, b + 800u + 4u * j, 4);
    hd_cmov_u32(in_r, &e, ent);
    memcpy(b + 800u + 4u * j, &e, 4);
    f_chunk_put(a, r, c, 0);
}
/* Every chunk of bank bk rebuilt in slot order; a chunk is sealed and copied out at its last slot. */
static void f_lanes_put(uint32_t bk, uint32_t s, const uint8_t *rec, uint32_t ent, uint64_t live) {
    const RCtx &r = g_r[bk]; RWorker &a = g_rw[0];
    uint64_t blk = s / 32u, c = blk / r.bpc;
    uint32_t j = s % 32u;
    if (s % (32u * r.bpc) == 0) {
        memset(a.buf, 0, r.payload);
        for (uint32_t b = 0; b < r.bpc; b++) memset(a.buf + b * RBLK + 800u, 0xff, 128u);
    }
    uint8_t *b = a.buf + (blk % r.bpc) * RBLK;
    uint32_t sh = j < 16u ? 0u : 4u, e = F_NOENT;
    for (uint32_t m = 0; m < PM; m++) b[16u * m + (j % 16u)] |= (uint8_t)(rec_lane_nibble(rec, m) << sh);
    hd_cmov_u32(live, &e, ent);
    memcpy(b + 800u + 4u * j, &e, 4);
    if ((s + 1u) % (32u * r.bpc) == 0 || s + 1u == g_f_F) f_chunk_put(a, r, c, 0);
}
static void f_lanes_flush(uint32_t bk) {
    /* chunks past the last slot's, if the region's chunk count has any */
    const RCtx &r = g_r[bk]; RWorker &a = g_rw[0];
    uint64_t c0 = (uint64_t)(g_f_F - 1u) / 32u / r.bpc + 1u;
    for (uint64_t c = c0; c < r.chunks; c++) {
        memset(a.buf, 0, r.payload);
        for (uint32_t b = 0; b < r.bpc; b++) memset(a.buf + b * RBLK + 800u, 0xff, 128u);
        f_chunk_put(a, r, c, 0);
    }
}
/* A delete: worker t's chunks, each rewritten; the lane of the slot hit, if any, becomes no entity. */
static int f_del_chunks(uint32_t t, uint32_t T, uint32_t hit) {
    const RCtx &r = g_r[f_live_bank()]; RWorker &a = g_rw[t];
    for (uint64_t c = r.chunks * t / T; c < r.chunks * (t + 1) / T; c++) {
        f_chunk_get(a, r, c);
        for (uint32_t b = 0; b < r.bpc; b++) {
            uint8_t *blk = a.buf + b * RBLK;
            uint64_t s0 = (c * r.bpc + b) * 32u;
            for (uint32_t j = 0; j < 32u; j++) {
                uint32_t e; memcpy(&e, blk + 800u + 4u * j, 4);
                hd_cmov_u32(hd_cmp_eq(s0 + j, (uint64_t)hit), &e, F_NOENT);
                memcpy(blk + 800u + 4u * j, &e, 4);
            }
        }
        f_chunk_put(a, r, c, t);
    }
    return 0;
}
#ifdef F_EVENTS
static void f_event(uint32_t t, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, uint32_t g, uint32_t h) { ocall_f_event(t, a, b, c, d, e, f, g, h); }
#endif
/* the code block's read-modify-write on shard q (every shard, every update), and a record's setup content. */
static void t_code_one(uint32_t q, uint32_t target, uint64_t keep, uint32_t slot, const uint8_t *code);
#ifdef T_LME
static void t_lme_setup_rec(uint32_t gid, uint8_t *out);
#define make_record t_lme_setup_rec
#endif
static void t_setup_rec(uint32_t gid, uint8_t *out) { make_record(gid, out); }
#ifdef T_LME
#undef make_record
#endif
#include "h3f.inc"
struct TCodeCtx { uint64_t keep; uint32_t slot; const uint8_t *code; };
static void t_code_fn(uint8_t *data, void *v) {
    const TCodeCtx *x = (const TCodeCtx *)v;
    t_code_store(data, x->keep, x->slot, x->code, (uint32_t)hd_cmp_eq(g_u.kind, 0u));
}
static void t_code_one(uint32_t q, uint32_t target, uint64_t keep, uint32_t slot, const uint8_t *code) {
    Shard *s = &g_sh[q];
    alignas(32) uint32_t oldv[MAXC], newv[MAXC];
    uint32_t lo = run_start(s, target, 1u), g = lo * s->S + q;
    run_labels(s, lo, 1u, oldv, newv);
    TCodeCtx x = {keep & hd_cmp_eq(g, target), slot, code};
    hd_coram_access_fn(&s->o[0], lo, oldv[0], newv[0], t_code_fn, &x);
}
/* The code score: the R scan's table for this query seed, looked up by register shuffle, so no load address depends on a code. */
static void t_lut(uint64_t qseed, uint8_t (*lut)[16]) {
    (void)qseed; memcpy(lut, g_qlut, sizeof(g_qlut));      /* the query's own table (e_qlut) */
}
static inline uint32_t t_score(const uint8_t *code, const uint8_t (*lut)[16]) {
    uint32_t sc = 0;
    for (uint32_t m = 0; m < T_CB; m++) {
        __m128i lo = _mm_set1_epi8((char)(code[m] & 15u)), hi = _mm_set1_epi8((char)(code[m] >> 4));
        sc += (uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_load_si128((const __m128i *)lut[2u * m]), lo)) & 0xffu;
        sc += (uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_load_si128((const __m128i *)lut[2u * m + 1u]), hi)) & 0xffu;
    }
    return sc;
}
/* The shard's stripe of the query's run, from enclave memory: d its offset, pq its records, cm the run's blocks per shard, lo_r its first local id. */
struct TStripe { uint32_t d, pq, cm, lo_r; uint64_t has; };
static TStripe t_stripe(const Shard *s, uint32_t start, uint32_t p) {
    TStripe t; uint32_t S = s->S;
    t.d = mod_s(s->q + S - mod_s(start, S), S);
    t.pq = 0; hd_cmov_u32(hd_cmp_a(p, t.d), &t.pq, div_s(p - t.d + S - 1u, S));
    t.cm = t_cm_s(p);
    t.has = hd_cmp_a(t.cm, g_t.rr);
    t.lo_r = run_start(s, start, 1u);
    return t;
}
/* The key's two fields: a record index u < T_UMAX in its low T_UBITS bits, a score of at most PM * 255 + 1 above them. ecall_t_codes refuses
 * kW > MAXC, so u < MAXC * 36 = 7,776; the score needs 14 bits. */
#define T_UBITS 13u
static_assert(MAXC * T_CPB <= (1u << T_UBITS), "h3t: record index does not fit the key's low field");
static_assert(((uint64_t)(PM * 255u + 1u) << T_UBITS) < (1ull << 32), "h3t: code score does not fit above the index");
static uint32_t g_tt_id[MAXS][T_RMAX];
static uint64_t g_tt_ok[MAXS][T_RMAX];
/* First tier on shard q: ceil(ceil(W / S) / 36) code-block accesses, public in W; the first ceil(pq / 36) are real when the run has codes,
 * the rest dummies. Every code is scored and an oblivious top rr kept. The key is (score + 1) << 13 | (8191 - u), unique per record, so
 * equal scores go to the earlier record whatever order insertions displace them in (bounds asserted at T_UBITS). A run without codes has at most rr
 * records on the shard, and the fetch list is then the stripe itself. */
int ecall_t_codes(uint32_t q, uint64_t qseed) {
    FQStep st_(FQ_TC, q); if (!st_.ok) return -9;
    Shard *s = &g_sh[q];
    if (!s->ready) HD_FATAL("h3u_codes_shard");          /* after the claim a failure aborts, so FQ_TC's done bit means codes were read */
    uint32_t S = s->S, rr = g_t.rr, W = g_q.w, cmW = (W + S - 1u) / S, kW = (cmW + T_CPB - 1u) / T_CPB;
    if (kW == 0 || kW > MAXC || kW + 2u > s->n[0]) HD_FATAL("h3u_codes_width");
    TStripe t = t_stripe(s, g_q.start, g_q.p);
    uint32_t kreal = 0, lo_c = t.lo_r + t.cm;
    hd_cmov_u32(t.has, &kreal, (t.pq + T_CPB - 1u) / T_CPB);
    hd_cmov_u32(hd_cmp_a(lo_c, s->n[0] - kW), &lo_c, s->n[0] - kW);
    alignas(32) uint32_t oldv[MAXC], newv[MAXC], rnd[MAXC];
    run_labels_p(s, lo_c, kW, kreal, oldv, newv);
    fresh_leaves(rnd, kW, s->o[0].N);
    alignas(16) uint8_t lut[PM][16];
    t_lut(qseed, lut);
    uint32_t top[T_RMAX], tid[T_RMAX];
    for (uint32_t i = 0; i < rr; i++) { top[i] = 0; tid[i] = t.lo_r; }
    uint8_t out[HD_DATA_BLOCK_SIZE];
    uint64_t mism = 0;
    for (uint32_t u = 0; u < kW; u++) {
        uint32_t id = HD_DUMMY_ID, ol = rnd[u], nl = rnd[u], got;
        uint64_t real = hd_cmp_a(kreal, u);
        hd_cmov_u32(real, &id, lo_c + u);
        hd_cmov_u32(real, &ol, oldv[u]);
        hd_cmov_u32(real, &nl, newv[u]);
        memset(out, 0, sizeof(out));
        hd_coram_access_labels(&s->o[0], id, 'r', NULL, out, ol, nl);
        memcpy(&got, out, 4);
        mism |= (uint64_t)((got ^ ((lo_c + u) * S + q)) & (uint32_t)(0u - (uint32_t)real));
        for (uint32_t c = 0; c < T_CPB; c++) {
            uint32_t ur = T_CPB * u + c, key = ((t_score(out + 8u + T_CB * c, lut) + 1u) << T_UBITS) | ((1u << T_UBITS) - 1u - ur), rid = t.lo_r + ur;
            uint32_t live = t_live_get(out, c);
            hd_cmov_u32(hd_cmp_eq(real & hd_cmp_a(t.pq, ur) & live, 0), &key, 0u);
            for (uint32_t i = 0; i < rr; i++) {
                uint64_t gt = hd_cmp_a(key, top[i]);
                uint32_t ot = top[i], oi = tid[i];
                hd_cmov_u32(gt, &top[i], key); hd_cmov_u32(gt, &tid[i], rid);
                hd_cmov_u32(gt, &key, ot); hd_cmov_u32(gt, &rid, oi);
            }
        }
    }
    for (uint32_t i = 0; i < rr; i++) {
        uint32_t fid = t.lo_r + i;
        uint64_t ok = hd_cmp_a(t.pq, i);
        hd_cmov_u32(t.has, &fid, tid[i]);
        hd_cmov_u64(t.has, &ok, hd_cmp_ne(top[i], 0));
        g_tt_id[q][i] = fid; g_tt_ok[q][i] = ok;
    }
    s->mism |= mism;
    if (mism) HD_FATAL("h3u_codes_mismatch");           /* a code block not the one expected aborts, as in a move */
    return 0;
}
/* Second tier on shard q: rr records fetched per id, each with its own lookup at the map level, as the scan arm's fetch. A slot with no
 * record reads the stripe's first block, a real access whose result is masked, so every slot makes the same access. Repeated ids chain. */
static void t_entry_update(uint8_t *data, void *vctx) { entry_update(data, vctx); }
int ecall_t_fetch(uint32_t q) {
    FQStep st_(FQ_TF, q); if (!st_.ok) return -9;
    Shard *s = &g_sh[q];
    uint32_t L = s->L, rr = g_t.rr, S = s->S;
    uint32_t b[NOR][T_RMAX];
    for (uint32_t i = 0; i < rr; i++) {
        uint32_t id = g_tt_id[q][i];
        hd_cmov_u32(hd_cmp_ae(id, s->n[0]), &id, 0u);
        b[0][i] = id;
    }
    for (uint32_t k = 1; k <= L; k++) for (uint32_t i = 0; i < rr; i++) b[k][i] = b[k - 1][i] / FAN;
    alignas(32) uint32_t oldv[216], newv[216], fresh[216], oldc[216];
    hd_coram_batch_labels(&s->o[L], b[L], rr, oldv, newv);
    for (uint32_t k = L; k >= 1u; k--) {
        fresh_leaves(fresh, rr, s->o[k - 1].N);
        for (uint32_t i = 0; i < rr; i++) {
            EntryCtx ec = {b[k - 1][i] % FAN, fresh[i], 0};
            hd_coram_access_fn(&s->o[k], b[k][i], oldv[i], newv[i], t_entry_update, &ec);
            oldc[i] = ec.old;
        }
        memcpy(oldv, oldc, rr * 4u); memcpy(newv, fresh, rr * 4u);
    }
    uint8_t out[HD_DATA_BLOCK_SIZE];
    uint64_t mism = 0;
    for (uint32_t i = 0; i < rr; i++) {
        uint32_t got, g = b[0][i] * S + q;
        hd_coram_access_labels(&s->o[0], b[0][i], 'r', NULL, out, oldv[i], newv[i]);
        memcpy(&got, out, 4);
        mism |= (uint64_t)(got ^ g);
        int32_t key = INT32_MIN; uint32_t gid = UINT32_MAX;
        uint64_t ok = g_tt_ok[q][i];
        { uint32_t re, rm; memcpy(&re, out + 8, 4); memcpy(&rm, out + 16, 4);   /* the entity's live record, or padding */
          ok &= hd_cmp_eq(re, g_q.ent) & hd_cmp_ne(rm, F_TOMBMARK); }
        hd_cmov_u32(ok, (uint32_t *)&key, (uint32_t)score_record(out));
        hd_cmov_u32(ok, &gid, g);
        s->key[i] = key; s->gid[i] = gid;
    }
    s->cmax = rr;
    s->mism |= mism;
    if (mism) HD_FATAL("h3u_fetch_mismatch");
    return 0;
}
/* Test only, after a two-tier query on ent with the same seed and query vector: the run part each shard should hold, recomputed in the
 * clear from the run's records, against what the query left in g_sh. Returns the number of wrong slots. */
// the shortlist is the top rr of the stripe's live codes under the query's key; every shortlisted id is live.
uint32_t ecall_t_ref(uint32_t ent, uint64_t qseed) {
    F_TESTONLY(UINT32_MAX);
    if (ent >= g_f.nU) return UINT32_MAX;
    FDirCtx x; memset(&x, 0, sizeof(x)); x.op = OP_READ;
    FDirE o = f_dir(ent, x); g_f.dirops--;
    alignas(16) uint8_t lut[PM][16];
    t_lut(qseed, lut);
    uint32_t bad = 0, rr = g_t.rr;
    std::vector<std::pair<int32_t, uint32_t>> e_cand;   /* every candidate of the merge, (key, id) */
    for (uint32_t q = 0; q < g_f.S; q++) {
        const Shard *s = &g_sh[q];
        TStripe t = t_stripe(s, o.start, o.p);
        std::vector<std::pair<uint32_t, uint32_t>> c;    /* (query key, record u) */
        uint8_t rec[F_REC], code[T_CB];
        auto live = [&](const uint8_t *r) {
            uint32_t re, rm; memcpy(&re, r + 8, 4); memcpy(&rm, r + 16, 4);
            return re == ent && rm != F_TOMBMARK;
        };
        if (t.has) {
            for (uint32_t u = 0; u < t.pq; u++) {
                f_read_one((t.lo_r + u) * s->S + q, rec);
                if (!live(rec)) continue;
                t_code_of(rec, code);
                c.push_back({((t_score(code, lut) + 1u) << T_UBITS) | ((1u << T_UBITS) - 1u - u), u});
            }
            std::sort(c.begin(), c.end(), [](const std::pair<uint32_t, uint32_t> &a, const std::pair<uint32_t, uint32_t> &b) { return a.first > b.first; });
        } else
            for (uint32_t u = 0; u < t.pq; u++) c.push_back({1u, u});
        if (s->cmax != rr) bad++;
        for (uint32_t i = 0; i < rr; i++) {
            bool ok = i < c.size();
            uint32_t id = ok ? t.lo_r + c[i].second : t.lo_r + i;
            if ((g_tt_ok[q][i] != 0) != ok || ((ok || !t.has) && g_tt_id[q][i] != id)) bad++;
            if (t.has && g_tt_ok[q][i] != 0) {
                uint32_t got = g_tt_id[q][i];
                if (got < t.lo_r || got - t.lo_r >= t.pq) bad++;
                else { f_read_one(got * s->S + q, rec); if (!live(rec)) bad++; }
            }
            int32_t key = INT32_MIN; uint32_t gid = UINT32_MAX;
            if (ok) {
                gid = (t.lo_r + c[i].second) * s->S + q; f_read_one(gid, rec); key = score_record(rec);
                if (t.has) {
                    if (!live(rec)) { key = INT32_MIN; gid = UINT32_MAX; }
                } else {
                    if (!live(rec)) { key = INT32_MIN; gid = UINT32_MAX; }
                }
            }
            e_cand.push_back({key, gid});
            if (s->key[i] != key || s->gid[i] != gid) {
                bad++;
#ifdef T_REFDBG
                { char m[256]; uint32_t rk = 0; for (auto &cc : c) if ((t.lo_r + cc.second) * s->S + q == s->gid[i]) rk = cc.first;
                  snprintf(m, sizeof(m), "REFDBG e=%u q=%u i=%u key=%d gid=%u | ref key=%d gid=%u codekey=%u | query gid codekey=%u pq=%u shortlist=%u/%u expected=%u/%u", ent, q, i, s->key[i], s->gid[i], key, gid, i < c.size() ? c[i].first : 0u, rk, t.pq, g_tt_id[q][i], g_tt_ok[q][i], id, (uint32_t)ok); ocall_print_string(m); }
#endif
            }
        }
    }
    /* R in the clear. Every live slot of the entity in the live bank, its code score from its sealed record's code under the
     * query's table, key (score << 17) | slot; the top F_K are R's shortlist, each scored on its payload record (through the tag's payload
     * id, which must equal the live g_pid's). The fetch's shortlist (g_rsi, g_rsk) must equal it, and the query's answer must be the top F_K
     * of the run part above and the rescored shortlist: the answer's keys in order equal the reference's, and every answer id is a
     * candidate carrying that key, once (ties may fall either way). */
    {
        uint32_t bk = f_live_bank();
        std::vector<std::pair<int32_t, uint32_t>> rc;      /* (code key, slot) */
        uint8_t rrec[F_REC], pay[F_REC];
        for (uint32_t s = 0; s < g_f.F; s++) {
            if (!(g_tag[s].fl & FL_OCC) || (g_tag[s].fl & FL_TOMB) || (uint32_t)(g_tag[s].key >> 32) != ent) continue;
            f_rec_read(s, rrec);
            uint32_t sc = 0;
            for (uint32_t m = 0; m < PM; m++) sc += lut[m][rec_lane_nibble(rrec, m)];
            rc.push_back({(int32_t)((sc << 17) | s), s});
        }
        std::sort(rc.begin(), rc.end(), [](const std::pair<int32_t, uint32_t> &a, const std::pair<int32_t, uint32_t> &b) { return a.first > b.first; });
        g_e_ref_r += !rc.empty();
        for (uint32_t r = 0; r < F_K; r++) {
            int32_t key = INT32_MIN; uint32_t gid = UINT32_MAX;
            if (r < rc.size()) {
                uint32_t s = rc[r].second;
                if (g_tag[s].pid != g_pid[bk][s]) bad++;
                f_pay_read(g_tag[s].pid, pay);
                uint32_t pe, pm; memcpy(&pe, pay + 8, 4); memcpy(&pm, pay + 16, 4);
                if (pe != ent || pm == F_TOMBMARK) bad++;
                else { key = score_record(pay); gid = 0x80000000u | s; }
            }
            if (g_rsk[r] != key || g_rsi[r] != gid) {
                bad++;
#ifdef T_REFDBG
                { char m[200]; snprintf(m, sizeof(m), "REFDBG_R e=%u r=%u query key=%d id=%u | ref key=%d id=%u", ent, r, g_rsk[r], g_rsi[r], key, gid); ocall_print_string(m); }
#endif
            }
            e_cand.push_back({key, gid});
        }
        std::vector<std::pair<int32_t, uint32_t>> all = e_cand;
        std::stable_sort(all.begin(), all.end(), [](const std::pair<int32_t, uint32_t> &a, const std::pair<int32_t, uint32_t> &b) { return a.first > b.first; });
        for (uint32_t r = 0; r < F_K; r++) {
            int32_t want = r < all.size() ? all[r].first : INT32_MIN;
            uint32_t id = g_e_ans[r]; int32_t got = INT32_MIN; bool found = id == UINT32_MAX, dup = false;
            if (id != UINT32_MAX) for (auto &c : e_cand) if (c.second == id) { got = c.first; found = true; }
            for (uint32_t j = 0; j < r; j++) dup |= id != UINT32_MAX && g_e_ans[j] == id;
            if (!found || dup || got != want) {
                bad++;
#ifdef T_REFDBG
                { char m[200]; snprintf(m, sizeof(m), "REFDBG_ANS e=%u r=%u id=%u key=%d want=%d found=%d dup=%d", ent, r, id, got, want, (int)found, (int)dup); ocall_print_string(m); }
#endif
            }
        }
    }
    return bad;
}
/* Test only: each slot's lane against its tag. Returns the number of wrong lanes. */
uint32_t ecall_f_lane_check(void) {
    F_TESTONLY(UINT32_MAX);
    const RCtx &r = g_r[f_live_bank()]; RWorker &a = g_rw[0];
    uint32_t bad = 0;
    for (uint32_t s = 0; s < g_f.F; s++) {
        uint64_t blk = s / 32u, c = blk / r.bpc;
        if (s % (32u * r.bpc) == 0) f_chunk_get(a, r, c);
        uint32_t e; memcpy(&e, a.buf + (blk % r.bpc) * RBLK + 800u + 4u * (s % 32u), 4);
        /* Read every slot at the public s, independent of its flags. The
         * comparison helpers use fixed control flow; mask selection cannot short-circuit. */
        uint64_t live = hd_cmp_ne(g_tag[s].fl & FL_OCC, 0u)
                      & hd_cmp_eq(g_tag[s].fl & FL_TOMB, 0u);
        uint32_t mask = 0u - (uint32_t)live;
        uint32_t ent = (uint32_t)(g_tag[s].key >> 32);
        uint32_t want = (ent & mask) | (F_NOENT & ~mask);
        bad += (uint32_t)hd_cmp_ne(e, want);
    }
    return bad;
}
/* Test only: an old copy of a chunk, or of a record slot, put back by the host must fail. Returns 2 when both fail. */
uint32_t ecall_f_replay_check(void) {
    F_TESTONLY(0u);
    const RCtx &r = g_r[f_live_bank()]; RWorker &a = g_rw[0];
    static uint8_t keep[64u * RBLK + 64u];
    uint32_t caught = 0;
    memcpy(keep, r.cipher, r.payload + 16u);
    if (r_crypt(a, r, 0, r.cipher, a.buf, false)) return 100;
    if (r_crypt(a, r, 0, a.buf, g_ct[0], true)) return 101;
    memcpy(r.cipher, g_ct[0], r.payload + 16u);
    uint8_t *cur = g_ct[1];
    memcpy(cur, r.cipher, r.payload + 16u);
    memcpy(r.cipher, keep, r.payload + 16u);
    caught += r_crypt(a, r, 0, r.cipher, a.buf, false) != 0;
    memcpy(r.cipher, cur, r.payload + 16u);
    if (r_crypt(a, r, 0, r.cipher, a.buf, false)) return 102;
    uint8_t rec[F_REC], old[F_REC + 16u];
    memcpy(old, f_recp(0), F_REC + 16u);
    f_rec_read(0, rec); f_rec_write(0, rec);
    uint8_t now[F_REC + 16u];
    memcpy(now, f_recp(0), F_REC + 16u);
    memcpy(f_recp(0), old, F_REC + 16u);
    caught += f_open_rec(0x5e3bc000u, 0, g_rv[0], f_recp(0), F_REC, rec) != 0;
    memcpy(f_recp(0), now, F_REC + 16u);
    return caught;
}
/* the payload reads are in the fetch, before the merge (ecall_f_rfetch below). The merge keeps the answer here. */
static void f_q_answers(const uint32_t *a, uint32_t n) { memcpy(g_q.ids, a, n * 4u); g_q.nids = n; }
static uint32_t g_last_k;                                /* payload reads of the last fetch, for the answer-length check (test stat 20) */
/* test only: a version counter set near its limit, for the version-wrap checks (1 a chunk of R, opened at its version, then sealed again at
 * val + 1; 2 a sealed slot; 3 a buffer row); 4 returns the payload reads of the last fetch. */
int ecall_t_tamper(uint32_t what, uint32_t idx, uint32_t val) {
    F_TESTONLY(-9);
    switch (what) {
        case 1: { uint32_t bk = f_live_bank(); if (idx >= g_r[bk].chunks || val == UINT32_MAX) return 1;
                  const RCtx &r = g_r[bk]; RWorker &a = g_rw[0];
                  f_chunk_get(a, r, idx); g_cver[bk][idx] = val; f_chunk_put(a, r, idx, 0); return 0; }
        case 2: if (idx >= g_f.F) return 1; g_rv[idx] = val; return 0;
        case 3: if (idx >= g_f.N) return 1; g_bv[idx] = val; return 0;
        case 4: return (int)g_last_k;
        default: return 1;
    }
}
/* R's shortlist and its payload reads, the step after every R scan and before the merge. The T x EVAL_K worker candidates
 * (keys (code score << 17) | slot, unique) go through one public 128-wide bitonic network, and its first F_K are R's shortlist: the top
 * F_K of the entity's live R records by code score, ties to the larger slot. Then the payload step: each shortlisted id from a full
 * vector pass over the live g_pid (a random id for a padding entry), one label pass over the payload map for all F_K
 * (hd_coram_batch_labels; a repeated id gets a chain of labels), and the F_K payload reads in shortlist order. A read record that is the
 * entity's live record is scored on its full vector (score_record), and that key enters the merge; a padding entry enters as padding.
 * Every loop bound is F_K, T, EVAL_K, 128 or F, and no branch, index or address depends on an id, a key or a record. */
int ecall_f_rfetch(const uint32_t *, uint32_t, uint32_t) {
    FQStep st_(FQ_FETCH, 0); F_REQ(st_.ok);
    const uint32_t K = F_K, ent = g_q.ent, T = g_f.S;
    uint32_t F = g_f.F, rnd[64], pid[64], ids[64];
    uint64_t frm[64];
    static int32_t lk[128]; static uint32_t li[128];
    for (uint32_t i = 0; i < 128u; i++) { lk[i] = INT32_MIN; li[i] = UINT32_MAX; }
    const uint32_t TW = T;
    if (T > 8u) HD_FATAL("e_fetch_workers");            /* T is public; r_scan refuses T > 8 */
    for (uint32_t t = 0; t < TW; t++) for (uint32_t j = 0; j < (uint32_t)EVAL_K; j++) { lk[t * EVAL_K + j] = g_rk[t][j]; li[t * EVAL_K + j] = g_ri[t][j]; }
    for (int k = 2; k <= 128; k *= 2) for (int j = k / 2; j > 0; j /= 2) for (int i = 0; i < 128; i++) {
        int o = i ^ j; if (o <= i) continue;
        int32_t x = lk[i], z = lk[o]; uint32_t xi = li[i], zi = li[o];
        int32_t sw = -(int32_t)((i & k) ? (x > z) : (x < z));
        lk[i] = (x & ~sw) | (z & sw); lk[o] = (z & ~sw) | (x & sw);
        li[i] = (xi & ~(uint32_t)sw) | (zi & (uint32_t)sw); li[o] = (zi & ~(uint32_t)sw) | (xi & (uint32_t)sw);
    }
    for (uint32_t r = 0; r < K; r++) ids[r] = li[r];
    const uint32_t *pidv = g_pid[f_live_bank()];          /* the live g_pid, the bank of the scan that found the slots */
    if (sgx_read_rand((uint8_t *)rnd, K * 4u) != SGX_SUCCESS) HD_FATAL("h3u_fetch_ids");
    uint8_t out[F_REC];
    uint64_t bad = 0;
    for (uint32_t r = 0; r < K; r++) {
        uint32_t id = ids[r];
        uint64_t from_r = hd_cmp_ne(id, UINT32_MAX) & hd_cmp_ne(id & 0x80000000u, 0);
        uint32_t slot = id & 0x7fffffffu;
        pid[r] = rnd[r] % F;
        __m256i sv = _mm256_set1_epi32((int)slot);
        __m256i inc = _mm256_set1_epi32(8), idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), found = _mm256_setzero_si256();
        const __m256i fr = _mm256_set1_epi32(-(int)from_r);
        uint32_t s = 0;
        for (; s + 8u <= F; s += 8u) {
            __m256i m = _mm256_and_si256(_mm256_cmpeq_epi32(idx, sv), fr);
            found = _mm256_or_si256(found, _mm256_and_si256(m, _mm256_loadu_si256((const __m256i *)(pidv + s))));
            idx = _mm256_add_epi32(idx, inc);
        }
        alignas(32) uint32_t fv[8]; _mm256_store_si256((__m256i *)fv, found);
        uint32_t got = fv[0] | fv[1] | fv[2] | fv[3] | fv[4] | fv[5] | fv[6] | fv[7];
        for (; s < F; s++) got |= pidv[s] & (0u - (uint32_t)(hd_cmp_eq(s, slot) & from_r));
        hd_cmov_u32(from_r, &pid[r], got);
        frm[r] = from_r;
    }
#ifdef T_TEST_REPEAT
    for (uint32_t r = 1; r < K; r++) { pid[r] = pid[0]; frm[r] = frm[0]; ids[r] = ids[0]; }   /* test build: every entry reads the first entry's id */
    uint8_t first[F_REC];
#endif
    uint32_t ov[64], nv[64];
    hd_coram_batch_labels(&g_rp[0], pid, K, ov, nv);
    for (uint32_t r = 0; r < K; r++) {
        hd_coram_access_labels(&g_rp[0], pid[r], 'r', NULL, out, ov[r], nv[r]);
        uint32_t e, mk; memcpy(&e, out + 8, 4); memcpy(&mk, out + 16, 4);
        bad |= frm[r] & hd_cmp_ne(e, ent);
        uint64_t ok = frm[r] & hd_cmp_eq(e, ent) & hd_cmp_ne(mk, F_TOMBMARK);
        int32_t key = INT32_MIN; uint32_t gid = UINT32_MAX;
        hd_cmov_u32(ok, (uint32_t *)&key, (uint32_t)score_record(out));
        hd_cmov_u32(ok, &gid, ids[r]);
        g_rsk[r] = key; g_rsi[r] = gid;
#ifdef T_TEST_REPEAT
        if (r == 0) memcpy(first, out, F_REC); else bad |= (uint64_t)(memcmp(first, out, F_REC) != 0);
#endif
    }
    g_rp_mism |= bad;
    if (bad) HD_FATAL("h3u_payload_mismatch");          /* a payload not of the query's entity aborts */
    g_last_k = K;
    return 0;                                            /* the merge, after this, ends the query */
}
#endif

/* H3Y_SETUP_A_ADAPTERS */

/* ---- H3Z_PASS: every ORAM position re-randomized after setup, before the first query ---- */
#ifdef H3F
#define Z_SHORT 0u
struct ZShard { uint32_t claim, next, cov[NOR]; };
static ZShard g_zs[MAXS];
static uint32_t g_z_ready, g_z_claim, g_z_pay_claim, g_z_pay_next;
static bool f_z_ready(void) { return __atomic_load_n(&g_z_ready, __ATOMIC_SEQ_CST) == 1u; }
/* setup has closed and the pass has not ended */
static inline bool z_open(void) { return __atomic_load_n(&g_life, __ATOMIC_SEQ_CST) == L_RUN && !f_z_ready(); }
/* extend a covered prefix [0, cov) by the block range [lo, lo + c) when it touches it (ranges come in order) */
static inline void z_cover(uint32_t *cov, uint32_t lo, uint32_t c) { if (lo <= *cov && lo + c > *cov) *cov = lo + c; }
int ecall_z_pass(uint32_t q, uint32_t r0, uint32_t nr) {
    if (q >= MAXS || q >= g_f.S || !g_sh[q].ready || !z_open()) return -9;
    ZShard &z = g_zs[q];
    if (__atomic_exchange_n(&z.claim, 1u, __ATOMIC_SEQ_CST)) return -8;
    if (!z_open()) { __atomic_store_n(&z.claim, 0u, __ATOMIC_SEQ_CST); return -9; }   /* re-checked under the claim */
    Shard *s = &g_sh[q];
    uint32_t m = s->n[0] - Z_SHORT, R = (m + MAXC - 1u) / MAXC, L = s->L;
    int rc;
    if (r0 != z.next || m < MAXC + 2u) rc = -7;
    else {
        uint32_t end = r0 + (nr < R - r0 ? nr : R - r0);
        alignas(32) uint32_t oldv[MAXC], newv[MAXC];
        for (uint32_t r = r0; r < end; r++) {
            uint32_t lo = r * MAXC;
            if (lo > m - MAXC) lo = m - MAXC;           /* public: the last run ends at the tree's last block */
            run_labels(s, lo, MAXC, oldv, newv);
            for (uint32_t u = 0; u < MAXC; u++) hd_coram_access_labels(&s->o[0], lo + u, 'r', NULL, NULL, oldv[u], newv[u]);
            z_cover(&z.cov[0], lo, MAXC);
            uint32_t lk = lo;                            /* run_labels' map blocks: lo[k] = lo[k-1] / FAN, clamped to n[k] - 2 */
            for (uint32_t k = 1; k <= L; k++) { lk /= FAN; if (lk > s->n[k] - 2u) lk = s->n[k] - 2u; z_cover(&z.cov[k], lk, 2u); }
        }
        z.next = end; rc = (int)(end - r0);
    }
    __atomic_store_n(&z.claim, 0u, __ATOMIC_SEQ_CST);
    return rc;
}
int ecall_z_pay(uint32_t k0, uint32_t nk) {
    if (!z_open() || g_rp_F[0] < 2u) return -9;
    if (__atomic_exchange_n(&g_z_pay_claim, 1u, __ATOMIC_SEQ_CST)) return -8;
    if (!z_open()) { __atomic_store_n(&g_z_pay_claim, 0u, __ATOMIC_SEQ_CST); return -9; }
    HdCoramState *st = &g_rp[0];
    uint32_t F = g_rp_F[0] - Z_SHORT;
    int rc;
    if (k0 != g_z_pay_next) rc = -7;
    else {
        uint32_t end = k0 + (nk < F - k0 ? nk : F - k0), fresh[64];
        for (uint32_t k = k0; k < end; k += 64u) {
            uint32_t c = end - k < 64u ? end - k : 64u;
            fresh_leaves(fresh, c, st->N);
            for (uint32_t i = 0; i < c; i++) {
                uint32_t old = st->posmap[k + i];       /* k is public */
                st->posmap[k + i] = fresh[i];
                hd_coram_access_labels(st, k + i, 'r', NULL, NULL, old, fresh[i]);
            }
        }
        g_z_pay_next = end; rc = (int)(end - k0);
    }
    __atomic_store_n(&g_z_pay_claim, 0u, __ATOMIC_SEQ_CST);
    return rc;
}
int ecall_z_done(void) {
    if (!z_open()) return -9;
    if (__atomic_exchange_n(&g_z_claim, 1u, __ATOMIC_SEQ_CST)) return -8;
    /* take every pass claim, and keep them all once the store opens, so no pass call can be inside or start again;
     * coverage is then read only while no pass call can write it */
    for (uint32_t q = 0; q < g_f.S; q++) if (__atomic_exchange_n(&g_zs[q].claim, 1u, __ATOMIC_SEQ_CST)) {
        for (uint32_t p = 0; p < q; p++) __atomic_store_n(&g_zs[p].claim, 0u, __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_z_claim, 0u, __ATOMIC_SEQ_CST); return -8; }
    if (__atomic_exchange_n(&g_z_pay_claim, 1u, __ATOMIC_SEQ_CST)) {
        for (uint32_t p = 0; p < g_f.S; p++) __atomic_store_n(&g_zs[p].claim, 0u, __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_z_claim, 0u, __ATOMIC_SEQ_CST); return -8; }
    for (uint32_t q = 0; q < g_f.S; q++) {
        const Shard *s = &g_sh[q];
        if (!s->ready) HD_FATAL("z_pass_shard");
        for (uint32_t k = 0; k <= s->L; k++) if (g_zs[q].cov[k] != s->n[k]) HD_FATAL("z_pass_coverage");
    }
    if (g_z_pay_next != g_rp_F[0]) HD_FATAL("z_pass_coverage");
    __atomic_store_n(&g_z_ready, 1u, __ATOMIC_SEQ_CST);
    return 0;
}
#endif
#ifdef H3F
static_assert(F_FMAX <= (1u << 17), "R's code key holds the slot in 17 bits");
#endif
