/*
 * hd_oblivious.h — Constant-time (oblivious) primitives.
 * Based on OblivCDN oblivious-primitives.h (Linux/GCC path only).
 * All functions are noinline to prevent the compiler reintroducing branches.
 */

#ifndef HD_OBLIVIOUS_H
#define HD_OBLIVIOUS_H

#include <stdint.h>
#include <stddef.h>
#include "hd_params.h"
#include "hd_types.h"
#include "hd_fatal.h"
#ifdef HD_NO_CMOV
/* HD_NO_CMOV -- no-CMOV cost-decomposition build.
 * Replaces constant-time CMOV primitives with plain branching. The DRAM
 * trace is unchanged; the CPU instruction trace becomes data-dependent.
 * This baseline measures the cost contributed by the doubly-oblivious
 * enforcement layer. NOT a deployment mode. */

#include <string.h>

/* Disable the SIMD/SSE2 paths that the rest of the file selects with
 * #if HD_AVX2_CMOV / HD_SSE2_CMOV. The doubly-oblivious primitive
 * definitions below this gate are #if-guarded out as well. */
#ifdef HD_AVX2_CMOV
# undef HD_AVX2_CMOV
#endif
#ifdef HD_SSE2_CMOV
# undef HD_SSE2_CMOV
#endif
#define HD_AVX2_CMOV 0
#define HD_SSE2_CMOV 0

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t hd_cmp_eq(uint64_t a, uint64_t b) { return (a == b) ? 1UL : 0UL; }
static inline __attribute__((always_inline, unused)) uint64_t hd_cmp_eq_inline(uint64_t a, uint64_t b) { return (a == b) ? 1UL : 0UL; }
static inline uint64_t hd_cmp_ne(uint64_t a, uint64_t b) { return (a != b) ? 1UL : 0UL; }
static inline uint64_t hd_cmp_ge(int64_t  a, int64_t  b) { return (a >= b) ? 1UL : 0UL; }
static inline uint64_t hd_cmp_g (int64_t  a, int64_t  b) { return (a >  b) ? 1UL : 0UL; }
static inline uint64_t hd_cmp_ae(uint64_t a, uint64_t b) { return (a >= b) ? 1UL : 0UL; }
static inline uint64_t hd_cmp_a (uint64_t a, uint64_t b) { return (a >  b) ? 1UL : 0UL; }
static inline uint64_t hd_cmp_f32_positive(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits - 1u) < 0x7FFFFFFFu) ? 1UL : 0UL;
}

static inline void hd_cmov_u32(uint64_t cond, uint32_t *dst, uint32_t src) {
    if (cond) { *dst = src; }
}
static inline __attribute__((always_inline, unused)) void hd_cmov_u32_inline(uint64_t cond, uint32_t *dst, uint32_t src) {
    if (cond) { *dst = src; }
}
static inline void hd_cmov_u64(uint64_t cond, uint64_t *dst, uint64_t src) {
    if (cond) { *dst = src; }
}
static inline void hd_cmov_buf(uint64_t cond, void *dst, const void *src, size_t len) {
    if (cond) { memcpy(dst, src, len); }
}

static inline void hd_cmov_buf_into_3(uint64_t cond0, void *dst0,
                                       uint64_t cond1, void *dst1,
                                       uint64_t cond2, void *dst2,
                                       const void *src, size_t len) {
    if (cond0) { memcpy(dst0, src, len); }
    if (cond1) { memcpy(dst1, src, len); }
    if (cond2) { memcpy(dst2, src, len); }
}

static inline void hd_cmov_hd_index_block_into_3(uint64_t cond0,
                                                   HdIndexBlock *dst0,
                                                   uint64_t cond1,
                                                   HdIndexBlock *dst1,
                                                   uint64_t cond2,
                                                   HdIndexBlock *dst2,
                                                   const HdIndexBlock *src) {
    if (cond0) { memcpy(dst0, src, sizeof(*src)); }
    if (cond1) { memcpy(dst1, src, sizeof(*src)); }
    if (cond2) { memcpy(dst2, src, sizeof(*src)); }
}

static inline void hd_cmov_hd_candidate(uint64_t cond,
                                          HdCandidate *dst,
                                          const HdCandidate *src) {
    if (cond) { memcpy(dst, src, sizeof(*src)); }
}

/* Mirror of the doubly-oblivious sentinel guard so cswap_buf failures
 * still surface a deterministic diagnostic. */
#define HD_CSWAP_BUF_MAX  1024

static inline void hd_cswap_buf(uint64_t cond, void *a, void *b, size_t len) {
    if (!cond) { return; }
    if (len > HD_CSWAP_BUF_MAX) { HD_FATAL("cswap_buf_oversize"); }
    unsigned char tmp[HD_CSWAP_BUF_MAX];
    memcpy(tmp, a, len);
    memcpy(a,   b, len);
    memcpy(b, tmp, len);
}

static inline void hd_cswap_hd_candidate(uint64_t cond,
                                           HdCandidate *a,
                                           HdCandidate *b) {
    if (!cond) { return; }
    HdCandidate tmp;
    memcpy(&tmp, a, sizeof(tmp));
    memcpy(a, b, sizeof(*a));
    memcpy(b, &tmp, sizeof(*b));
}

#ifdef __cplusplus
}
#endif

#endif /* HD_NO_CMOV */

/* ---------------------------------------------------------------- */
/* Doubly-oblivious primitives (default Huddle build).                  */
/* ---------------------------------------------------------------- */
#ifndef HD_NO_CMOV


#if HD_AVX2_CMOV
#include <immintrin.h>   /* AVX2: _mm256_blendv_epi8, _mm256_set1_epi64x */
#elif HD_SSE2_CMOV
#include <emmintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* --- Branchless comparisons — return 0 or 1 --- */

/* 1 if a == b, else 0 */
static uint64_t __attribute__((noinline, unused))
hd_cmp_eq(uint64_t a, uint64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmove %[one], %[ret];"
        "cmovne %[zero], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

static inline __attribute__((always_inline, unused)) uint64_t
hd_cmp_eq_inline(uint64_t a, uint64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmove %[one], %[ret];"
        "cmovne %[zero], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

/* 1 if a != b, else 0 */
static uint64_t __attribute__((noinline, unused))
hd_cmp_ne(uint64_t a, uint64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmove %[zero], %[ret];"
        "cmovne %[one], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

/* 1 if a >= b (signed), else 0 */
static uint64_t __attribute__((noinline, unused))
hd_cmp_ge(int64_t a, int64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmovl %[zero], %[ret];"
        "cmovge %[one], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

/* 1 if a > b (signed), else 0 */
static uint64_t __attribute__((noinline, unused))
hd_cmp_g(int64_t a, int64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmovle %[zero], %[ret];"
        "cmovg %[one], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

/* 1 if a >= b (unsigned), else 0 */
static uint64_t __attribute__((noinline, unused))
hd_cmp_ae(uint64_t a, uint64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmovb %[zero], %[ret];"
        "cmovae %[one], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

/* 1 if a > b (unsigned), else 0 */
static uint64_t __attribute__((noinline, unused))
hd_cmp_a(uint64_t a, uint64_t b) {
    uint64_t ret, one = 1UL, zero = 0UL;
    asm volatile(
        "cmp %[b], %[a];"
        "cmovbe %[zero], %[ret];"
        "cmova %[one], %[ret];"
        : [ret] "=r" (ret)
        : [a] "r" (a), [b] "r" (b),
          [one] "r" (one), [zero] "r" (zero)
    );
    return ret;
}

static inline uint64_t __attribute__((always_inline, unused))
hd_cmp_f32_positive(float x) {
    uint32_t bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    return ((bits - 1u) < 0x7FFFFFFFu) ? 1UL : 0UL;
}

/* --- Scalar conditional move: *dst = cond ? src : *dst --- */

static void __attribute__((noinline, unused))
hd_cmov_u32(uint64_t cond, uint32_t *dst, uint32_t src) {
    uint32_t old = *dst;
    asm volatile(
        "test %[c], %[c];"
        "cmovnz %[s], %[old];"
        : [old] "+r" (old)
        : [c] "r" (cond), [s] "r" (src)
    );
    *dst = old;
}

static inline __attribute__((always_inline, unused)) void
hd_cmov_u32_inline(uint64_t cond, uint32_t *dst, uint32_t src) {
    uint32_t old = *dst;
    asm volatile(
        "test %[c], %[c];"
        "cmovnz %[s], %[old];"
        : [old] "+r" (old)
        : [c] "r" (cond), [s] "r" (src)
    );
    *dst = old;
}

static void __attribute__((noinline, unused))
hd_cmov_u64(uint64_t cond, uint64_t *dst, uint64_t src) {
    uint64_t old = *dst;
    asm volatile(
        "test %[c], %[c];"
        "cmovnz %[s], %[old];"
        : [old] "+r" (old)
        : [c] "r" (cond), [s] "r" (src)
    );
    *dst = old;
}

/* --- Internal: 8-byte and byte-stride conditional memcpy (from OblivCDN) --- */

static size_t __attribute__((noinline, unused))
hd_memcpy_8(uint64_t pred, void *dst, const void *src, size_t size) {
    size_t cnt = (size >> 3);
    asm volatile(
        "push   %%r15;"
        "push   %%r14;"
        "push   %%r13;"
        "push   %%r12;"
        "xor    %%r15, %%r15;"
        "loop_start_8_%=:"
        "cmp    %%r15, %[cnt];"
        "je     out_8_%=;"
        "mov    (%[dst], %%r15, 8), %%r12;"
        "mov    (%[src], %%r15, 8), %%r13;"
        "test   %[pred], %[pred];"
        "cmovz  %%r12, %%r14;"
        "cmovnz %%r13, %%r14;"
        "mov    %%r14, (%[dst], %%r15, 8);"
        "inc    %%r15;"
        "jmp    loop_start_8_%=;"
        "out_8_%=:"
        "pop    %%r12;"
        "pop    %%r13;"
        "pop    %%r14;"
        "pop    %%r15;"
        :
        : [dst] "r" (dst), [src] "r" (src),
          [cnt] "r" (cnt), [pred] "r" (pred)
        : "memory"
    );
    return size;
}

static size_t __attribute__((noinline, unused))
hd_memcpy_byte(uint64_t pred, void *dst, const void *src, size_t size) {
    asm volatile(
        "push   %%r15;"
        "push   %%r14;"
        "push   %%r13;"
        "push   %%r12;"
        "xor    %%r15, %%r15;"
        "loop_start_b_%=:"
        "cmp    %%r15, %[cnt];"
        "je     out_b_%=;"
        "movb   (%[dst], %%r15, 1), %%r12b;"
        "movb   (%[src], %%r15, 1), %%r13b;"
        "test   %[pred], %[pred];"
        "cmovz  %%r12, %%r14;"
        "cmovnz %%r13, %%r14;"
        "movb   %%r14b, (%[dst], %%r15, 1);"
        "inc    %%r15;"
        "jmp    loop_start_b_%=;"
        "out_b_%=:"
        "pop    %%r12;"
        "pop    %%r13;"
        "pop    %%r14;"
        "pop    %%r15;"
        :
        : [dst] "r" (dst), [src] "r" (src),
          [cnt] "r" (size), [pred] "r" (pred)
        : "memory"
    );
    return size;
}

/* --- Buffer conditional move: dst = cond ? src : dst, for len bytes.
 *     HD_AVX2_CMOV: 32-byte VPBLENDVB stride (highest throughput).
 *     HD_SSE2_CMOV: 16-byte SSE2 stride (default).
 *     Otherwise:     scalar 8-byte + byte tail. --- */

static void __attribute__((noinline, unused))
hd_cmov_buf(uint64_t cond, void *dst, const void *src, size_t len) {
#if HD_AVX2_CMOV
    /* All-ones or all-zeros mask; MSB of every byte lane is uniform,
     * satisfying VPBLENDVB's byte-level selection contract. */
    const __m256i mask256 = _mm256_set1_epi64x(-(int64_t)(!!cond));
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;

    for (; i + 32 <= len; i += 32) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(s + i));
        __m256i dv = _mm256_loadu_si256((const __m256i *)(d + i));
        /* blendv selects sv where mask MSB==1 (cond!=0), dv otherwise. */
        __m256i result = _mm256_blendv_epi8(dv, sv, mask256);
        _mm256_storeu_si256((__m256i *)(d + i), result);
    }
    /* 16-byte tail using SSE2 PBLENDVB (included via immintrin.h). */
    if (i + 16 <= len) {
        const __m128i mask128 = _mm_set1_epi64x(-(int64_t)(!!cond));
        __m128i sv = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i dv = _mm_loadu_si128((const __m128i *)(d + i));
        __m128i result = _mm_blendv_epi8(dv, sv, mask128);
        _mm_storeu_si128((__m128i *)(d + i), result);
        i += 16;
    }
    if (i + 8 <= len) {
        hd_memcpy_8(cond, d + i, s + i, 8);
        i += 8;
    }
    if (i < len) {
        hd_memcpy_byte(cond, d + i, s + i, len - i);
    }
#elif HD_SSE2_CMOV
    const __m128i mask = _mm_set1_epi64x(-(int64_t)(!!cond));
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;

    for (; i + 16 <= len; i += 16) {
        __m128i sv = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i dv = _mm_loadu_si128((const __m128i *)(d + i));
        __m128i blended = _mm_or_si128(_mm_and_si128(mask, sv),
                                       _mm_andnot_si128(mask, dv));
        _mm_storeu_si128((__m128i *)(d + i), blended);
    }
    if (i + 8 <= len) {
        hd_memcpy_8(cond, d + i, s + i, 8);
        i += 8;
    }
    if (i < len) {
        hd_memcpy_byte(cond, d + i, s + i, len - i);
    }
#else
    size_t bulk = (len >> 3) << 3;
    size_t tail = len & 7;
    if (bulk != 0) {
        hd_memcpy_8(cond, dst, src, bulk);
    }
    if (tail != 0) {
        hd_memcpy_byte(cond, (uint8_t *)dst + bulk,
                        (const uint8_t *)src + bulk, tail);
    }
#endif
}

/* --- Three-way buffer conditional move.
 *
 * Exit state:
 *   - For each byte offset k in [0, len), dst0[k] is written with src[k]
 *     iff cond0 is non-zero, otherwise it retains its entry value.
 *     dst1[k] and dst2[k] follow the same independent rule under cond1
 *     and cond2.
 *   - For fixed public len and fixed public dst0/dst1/dst2 pointers, the
 *     same loops, tail branches, src loads, destination loads, and
 *     destination stores execute for every (cond0, cond1, cond2, src)
 *     tuple. The instruction stream and memory-access schedule are
 *     independent of the condition values and of all buffer contents.
 *     The destination addresses are exactly the three public ranges.
 *
 * Approach:
 *   - Each full chunk loads src once, then performs three unconditional
 *     dst load/blend/store sequences. The per-destination masks select
 *     src bytes or old dst bytes independently, so 0, 1, 2, or 3 set
 *     conditions are all handled without condition-dependent control flow.
 *   - AVX2 constructs each mask as _mm256_set1_epi64x(-(int64_t)(!!condi));
 *     this produces all-zero lanes when condi==0 and all-one lanes for
 *     any non-zero condi. VPBLENDVB then selects src where the byte MSB
 *     of the corresponding mask lane is set, otherwise old dst.
 *   - The shared work is the source load per vector chunk. The three
 *     destination loads and stores remain separate because the dst ranges
 *     are independent public memory locations.
 *   - 8-byte and byte tails delegate once per (condi, dsti) pair to the
 *     constant-time scalar helpers used by the base buffer primitive.
 */
static void __attribute__((noinline, unused))
hd_cmov_buf_into_3(uint64_t cond0, void *dst0,
                    uint64_t cond1, void *dst1,
                    uint64_t cond2, void *dst2,
                    const void *src, size_t len) {
#if HD_AVX2_CMOV
    const __m256i mask0_256 = _mm256_set1_epi64x(-(int64_t)(!!cond0));
    const __m256i mask1_256 = _mm256_set1_epi64x(-(int64_t)(!!cond1));
    const __m256i mask2_256 = _mm256_set1_epi64x(-(int64_t)(!!cond2));
    uint8_t *d0 = (uint8_t *)dst0;
    uint8_t *d1 = (uint8_t *)dst1;
    uint8_t *d2 = (uint8_t *)dst2;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;

    for (; i + 32 <= len; i += 32) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(s + i));
        __m256i d0v = _mm256_loadu_si256((const __m256i *)(d0 + i));
        __m256i d1v = _mm256_loadu_si256((const __m256i *)(d1 + i));
        __m256i d2v = _mm256_loadu_si256((const __m256i *)(d2 + i));
        d0v = _mm256_blendv_epi8(d0v, sv, mask0_256);
        d1v = _mm256_blendv_epi8(d1v, sv, mask1_256);
        d2v = _mm256_blendv_epi8(d2v, sv, mask2_256);
        _mm256_storeu_si256((__m256i *)(d0 + i), d0v);
        _mm256_storeu_si256((__m256i *)(d1 + i), d1v);
        _mm256_storeu_si256((__m256i *)(d2 + i), d2v);
    }
    if (i + 16 <= len) {
        const __m128i mask0_128 = _mm_set1_epi64x(-(int64_t)(!!cond0));
        const __m128i mask1_128 = _mm_set1_epi64x(-(int64_t)(!!cond1));
        const __m128i mask2_128 = _mm_set1_epi64x(-(int64_t)(!!cond2));
        __m128i sv = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i d0v = _mm_loadu_si128((const __m128i *)(d0 + i));
        __m128i d1v = _mm_loadu_si128((const __m128i *)(d1 + i));
        __m128i d2v = _mm_loadu_si128((const __m128i *)(d2 + i));
        d0v = _mm_blendv_epi8(d0v, sv, mask0_128);
        d1v = _mm_blendv_epi8(d1v, sv, mask1_128);
        d2v = _mm_blendv_epi8(d2v, sv, mask2_128);
        _mm_storeu_si128((__m128i *)(d0 + i), d0v);
        _mm_storeu_si128((__m128i *)(d1 + i), d1v);
        _mm_storeu_si128((__m128i *)(d2 + i), d2v);
        i += 16;
    }
    if (i + 8 <= len) {
        hd_memcpy_8(cond0, d0 + i, s + i, 8);
        hd_memcpy_8(cond1, d1 + i, s + i, 8);
        hd_memcpy_8(cond2, d2 + i, s + i, 8);
        i += 8;
    }
    if (i < len) {
        size_t tail = len - i;
        hd_memcpy_byte(cond0, d0 + i, s + i, tail);
        hd_memcpy_byte(cond1, d1 + i, s + i, tail);
        hd_memcpy_byte(cond2, d2 + i, s + i, tail);
    }
#elif HD_SSE2_CMOV
    const __m128i mask0 = _mm_set1_epi64x(-(int64_t)(!!cond0));
    const __m128i mask1 = _mm_set1_epi64x(-(int64_t)(!!cond1));
    const __m128i mask2 = _mm_set1_epi64x(-(int64_t)(!!cond2));
    uint8_t *d0 = (uint8_t *)dst0;
    uint8_t *d1 = (uint8_t *)dst1;
    uint8_t *d2 = (uint8_t *)dst2;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;

    for (; i + 16 <= len; i += 16) {
        __m128i sv = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i d0v = _mm_loadu_si128((const __m128i *)(d0 + i));
        __m128i d1v = _mm_loadu_si128((const __m128i *)(d1 + i));
        __m128i d2v = _mm_loadu_si128((const __m128i *)(d2 + i));
        d0v = _mm_or_si128(_mm_and_si128(mask0, sv),
                           _mm_andnot_si128(mask0, d0v));
        d1v = _mm_or_si128(_mm_and_si128(mask1, sv),
                           _mm_andnot_si128(mask1, d1v));
        d2v = _mm_or_si128(_mm_and_si128(mask2, sv),
                           _mm_andnot_si128(mask2, d2v));
        _mm_storeu_si128((__m128i *)(d0 + i), d0v);
        _mm_storeu_si128((__m128i *)(d1 + i), d1v);
        _mm_storeu_si128((__m128i *)(d2 + i), d2v);
    }
    if (i + 8 <= len) {
        hd_memcpy_8(cond0, d0 + i, s + i, 8);
        hd_memcpy_8(cond1, d1 + i, s + i, 8);
        hd_memcpy_8(cond2, d2 + i, s + i, 8);
        i += 8;
    }
    if (i < len) {
        size_t tail = len - i;
        hd_memcpy_byte(cond0, d0 + i, s + i, tail);
        hd_memcpy_byte(cond1, d1 + i, s + i, tail);
        hd_memcpy_byte(cond2, d2 + i, s + i, tail);
    }
#else
    size_t bulk = (len >> 3) << 3;
    size_t tail = len & 7;
    if (bulk != 0) {
        hd_memcpy_8(cond0, dst0, src, bulk);
        hd_memcpy_8(cond1, dst1, src, bulk);
        hd_memcpy_8(cond2, dst2, src, bulk);
    }
    if (tail != 0) {
        hd_memcpy_byte(cond0, (uint8_t *)dst0 + bulk,
                        (const uint8_t *)src + bulk, tail);
        hd_memcpy_byte(cond1, (uint8_t *)dst1 + bulk,
                        (const uint8_t *)src + bulk, tail);
        hd_memcpy_byte(cond2, (uint8_t *)dst2 + bulk,
                        (const uint8_t *)src + bulk, tail);
    }
#endif
}

/* --- Fixed-shape HdIndexBlock three-way conditional move.
 *
 * Equivalent to hd_cmov_buf_into_3(..., sizeof(HdIndexBlock)), but the
 * byte count is compile-time fixed.  Destination pointers are supplied by
 * public loop indices at call sites; conditions gate only the selected values.
 */
static void __attribute__((noinline, unused))
hd_cmov_hd_index_block_into_3(uint64_t cond0, HdIndexBlock *dst0,
                                uint64_t cond1, HdIndexBlock *dst1,
                                uint64_t cond2, HdIndexBlock *dst2,
                                const HdIndexBlock *src) {
    const uint64_t m0 = (uint64_t)0 - hd_cmp_ne(cond0, 0);
    const uint64_t m1 = (uint64_t)0 - hd_cmp_ne(cond1, 0);
    const uint64_t m2 = (uint64_t)0 - hd_cmp_ne(cond2, 0);
    uint8_t *d0 = (uint8_t *)dst0;
    uint8_t *d1 = (uint8_t *)dst1;
    uint8_t *d2 = (uint8_t *)dst2;
    const uint8_t *s = (const uint8_t *)src;
    size_t off = 0;

#if HD_AVX2_CMOV
    const __m256i mask0_256 = _mm256_set1_epi64x((int64_t)m0);
    const __m256i mask1_256 = _mm256_set1_epi64x((int64_t)m1);
    const __m256i mask2_256 = _mm256_set1_epi64x((int64_t)m2);
    enum { HD_IBLOCK_AVX2_CHUNKS = HD_INDEX_BLOCK_SIZE / 32u };
    for (size_t chunk = 0; chunk < HD_IBLOCK_AVX2_CHUNKS; chunk++) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(s + off));
        __m256i d0v = _mm256_loadu_si256((const __m256i *)(d0 + off));
        __m256i d1v = _mm256_loadu_si256((const __m256i *)(d1 + off));
        __m256i d2v = _mm256_loadu_si256((const __m256i *)(d2 + off));
        d0v = _mm256_blendv_epi8(d0v, sv, mask0_256);
        d1v = _mm256_blendv_epi8(d1v, sv, mask1_256);
        d2v = _mm256_blendv_epi8(d2v, sv, mask2_256);
        _mm256_storeu_si256((__m256i *)(d0 + off), d0v);
        _mm256_storeu_si256((__m256i *)(d1 + off), d1v);
        _mm256_storeu_si256((__m256i *)(d2 + off), d2v);
        off += 32u;
    }
    if (off + 16u <= HD_INDEX_BLOCK_SIZE) {
        const __m128i mask0_128 = _mm_set1_epi64x((int64_t)m0);
        const __m128i mask1_128 = _mm_set1_epi64x((int64_t)m1);
        const __m128i mask2_128 = _mm_set1_epi64x((int64_t)m2);
        __m128i sv = _mm_loadu_si128((const __m128i *)(s + off));
        __m128i d0v = _mm_loadu_si128((const __m128i *)(d0 + off));
        __m128i d1v = _mm_loadu_si128((const __m128i *)(d1 + off));
        __m128i d2v = _mm_loadu_si128((const __m128i *)(d2 + off));
        d0v = _mm_blendv_epi8(d0v, sv, mask0_128);
        d1v = _mm_blendv_epi8(d1v, sv, mask1_128);
        d2v = _mm_blendv_epi8(d2v, sv, mask2_128);
        _mm_storeu_si128((__m128i *)(d0 + off), d0v);
        _mm_storeu_si128((__m128i *)(d1 + off), d1v);
        _mm_storeu_si128((__m128i *)(d2 + off), d2v);
        off += 16u;
    }
#endif

#if HD_AVX2_CMOV
    enum { HD_IBLOCK_U64_CHUNKS = (HD_INDEX_BLOCK_SIZE % 16u) / 8u };
#else
    enum { HD_IBLOCK_U64_CHUNKS = HD_INDEX_BLOCK_SIZE / 8u };
#endif
    for (size_t chunk = 0; chunk < HD_IBLOCK_U64_CHUNKS; chunk++) {
        uint64_t sv, d0v, d1v, d2v;
        __builtin_memcpy(&sv, s + off, sizeof(sv));
        __builtin_memcpy(&d0v, d0 + off, sizeof(d0v));
        __builtin_memcpy(&d1v, d1 + off, sizeof(d1v));
        __builtin_memcpy(&d2v, d2 + off, sizeof(d2v));
        d0v ^= (d0v ^ sv) & m0;
        d1v ^= (d1v ^ sv) & m1;
        d2v ^= (d2v ^ sv) & m2;
        __builtin_memcpy(d0 + off, &d0v, sizeof(d0v));
        __builtin_memcpy(d1 + off, &d1v, sizeof(d1v));
        __builtin_memcpy(d2 + off, &d2v, sizeof(d2v));
        off += 8u;
    }
    enum { HD_IBLOCK_BYTE_TAIL = HD_INDEX_BLOCK_SIZE % 8u };
    const uint8_t b0 = (uint8_t)m0;
    const uint8_t b1 = (uint8_t)m1;
    const uint8_t b2 = (uint8_t)m2;
    for (size_t k = 0; k < HD_IBLOCK_BYTE_TAIL; k++) {
        uint8_t sv = s[off + k];
        d0[off + k] ^= (uint8_t)((d0[off + k] ^ sv) & b0);
        d1[off + k] ^= (uint8_t)((d1[off + k] ^ sv) & b1);
        d2[off + k] ^= (uint8_t)((d2[off + k] ^ sv) & b2);
    }
}

/* --- Fixed-shape HdCandidate conditional move. */
static void __attribute__((noinline, unused))
hd_cmov_hd_candidate(uint64_t cond, HdCandidate *dst,
                       const HdCandidate *src) {
    const uint64_t m = (uint64_t)0 - hd_cmp_ne(cond, 0);
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t off = 0;

#if HD_AVX2_CMOV
    const __m256i mask256 = _mm256_set1_epi64x((int64_t)m);
    enum { HD_CAND_AVX2_CHUNKS = HD_INDEX_ENTRY_SIZE / 32u };
    for (size_t chunk = 0; chunk < HD_CAND_AVX2_CHUNKS; chunk++) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(s + off));
        __m256i dv = _mm256_loadu_si256((const __m256i *)(d + off));
        dv = _mm256_blendv_epi8(dv, sv, mask256);
        _mm256_storeu_si256((__m256i *)(d + off), dv);
        off += 32u;
    }
    if (off + 16u <= HD_INDEX_ENTRY_SIZE) {
        const __m128i mask128 = _mm_set1_epi64x((int64_t)m);
        __m128i sv = _mm_loadu_si128((const __m128i *)(s + off));
        __m128i dv = _mm_loadu_si128((const __m128i *)(d + off));
        dv = _mm_blendv_epi8(dv, sv, mask128);
        _mm_storeu_si128((__m128i *)(d + off), dv);
        off += 16u;
    }
#endif

#if HD_AVX2_CMOV
    enum { HD_CAND_U64_CHUNKS = (HD_INDEX_ENTRY_SIZE % 16u) / 8u };
#else
    enum { HD_CAND_U64_CHUNKS = HD_INDEX_ENTRY_SIZE / 8u };
#endif
    for (size_t chunk = 0; chunk < HD_CAND_U64_CHUNKS; chunk++) {
        uint64_t sv, dv;
        __builtin_memcpy(&sv, s + off, sizeof(sv));
        __builtin_memcpy(&dv, d + off, sizeof(dv));
        dv ^= (dv ^ sv) & m;
        __builtin_memcpy(d + off, &dv, sizeof(dv));
        off += 8u;
    }
    enum { HD_CAND_BYTE_TAIL = HD_INDEX_ENTRY_SIZE % 8u };
    const uint8_t b = (uint8_t)m;
    for (size_t k = 0; k < HD_CAND_BYTE_TAIL; k++) {
        d[off + k] ^= (uint8_t)((d[off + k] ^ s[off + k]) & b);
    }
}

/* max buffer size for cswap — must be >= largest block type we sort */
#define HD_CSWAP_BUF_MAX  1024

/* --- Conditional swap: if cond, swap a and b (len bytes).
 *     Used by bitonic sort. --- */

#if HD_AVX2_CMOV
static void __attribute__((noinline, unused))
hd_cswap_buf_avx2(uint64_t cond, void *a, void *b, size_t len) {
    if (len > HD_CSWAP_BUF_MAX) HD_FATAL("cswap_buf_oversize");
    const __m256i mask256 = _mm256_set1_epi64x(-(int64_t)(!!cond));
    uint8_t *pa = (uint8_t *)a;
    uint8_t *pb = (uint8_t *)b;
    size_t i = 0;

    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(pa + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(pb + i));
        __m256i diff = _mm256_and_si256(_mm256_xor_si256(va, vb), mask256);
        _mm256_storeu_si256((__m256i *)(pa + i), _mm256_xor_si256(va, diff));
        _mm256_storeu_si256((__m256i *)(pb + i), _mm256_xor_si256(vb, diff));
    }
    if (i < len) {
        /* tail via hd_cmov_buf (already AVX2-pathed) */
        uint8_t tmp[HD_CSWAP_BUF_MAX];
        size_t tail = len - i;
        for (size_t k = 0; k < tail; k++) tmp[k] = pa[i + k];
        hd_cmov_buf(cond, pa + i, pb + i, tail);
        hd_cmov_buf(cond, pb + i, tmp, tail);
    }
}
#endif

#if HD_SSE2_CMOV
static void __attribute__((noinline, unused))
hd_cswap_buf_sse2(uint64_t cond, void *a, void *b, size_t len) {
    /* len is a public param (block size), so this branch is safe */
    if (len > HD_CSWAP_BUF_MAX) HD_FATAL("cswap_buf_oversize");
    const __m128i mask = _mm_set1_epi64x(-(int64_t)(!!cond));
    uint8_t *pa = (uint8_t *)a;
    uint8_t *pb = (uint8_t *)b;
    size_t i = 0;

    for (; i + 16 <= len; i += 16) {
        __m128i va = _mm_loadu_si128((const __m128i *)(pa + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(pb + i));
        __m128i diff = _mm_xor_si128(va, vb);
        diff = _mm_and_si128(diff, mask);
        va = _mm_xor_si128(va, diff);
        vb = _mm_xor_si128(vb, diff);
        _mm_storeu_si128((__m128i *)(pa + i), va);
        _mm_storeu_si128((__m128i *)(pb + i), vb);
    }
    if (i < len) {
        uint8_t tmp[HD_CSWAP_BUF_MAX];
        size_t tail = len - i;
        for (size_t k = 0; k < tail; k++) tmp[k] = pa[i + k];
        hd_cmov_buf(cond, pa + i, pb + i, tail);
        hd_cmov_buf(cond, pb + i, tmp, tail);
    }
}
#endif

static void __attribute__((noinline, unused))
hd_cswap_buf(uint64_t cond, void *a, void *b, size_t len) {
#if HD_AVX2_CMOV
    hd_cswap_buf_avx2(cond, a, b, len);
#elif HD_SSE2_CMOV
    hd_cswap_buf_sse2(cond, a, b, len);
#else
    /* len is a public param (block size), so this branch is safe */
    if (len > HD_CSWAP_BUF_MAX) HD_FATAL("cswap_buf_oversize");
    uint8_t tmp[HD_CSWAP_BUF_MAX];
    for (size_t i = 0; i < len; i++) tmp[i] = ((uint8_t *)a)[i];
    hd_cmov_buf(cond, a, b, len);       /* a = cond ? b : a */
    hd_cmov_buf(cond, b, tmp, len);     /* b = cond ? old_a : b */
#endif
}

/* --- Fixed-shape HdCandidate conditional swap. */
static void __attribute__((noinline, unused))
hd_cswap_hd_candidate(uint64_t cond, HdCandidate *a, HdCandidate *b) {
    const uint64_t m = (uint64_t)0 - hd_cmp_ne(cond, 0);
    uint8_t *pa = (uint8_t *)a;
    uint8_t *pb = (uint8_t *)b;
    size_t off = 0;

#if HD_AVX2_CMOV
    const __m256i mask256 = _mm256_set1_epi64x((int64_t)m);
    enum { HD_CAND_SWAP_AVX2_CHUNKS = HD_INDEX_ENTRY_SIZE / 32u };
    for (size_t chunk = 0; chunk < HD_CAND_SWAP_AVX2_CHUNKS; chunk++) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(pa + off));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(pb + off));
        __m256i diff = _mm256_and_si256(_mm256_xor_si256(va, vb), mask256);
        _mm256_storeu_si256((__m256i *)(pa + off), _mm256_xor_si256(va, diff));
        _mm256_storeu_si256((__m256i *)(pb + off), _mm256_xor_si256(vb, diff));
        off += 32u;
    }
    if (off + 16u <= HD_INDEX_ENTRY_SIZE) {
        const __m128i mask128 = _mm_set1_epi64x((int64_t)m);
        __m128i va = _mm_loadu_si128((const __m128i *)(pa + off));
        __m128i vb = _mm_loadu_si128((const __m128i *)(pb + off));
        __m128i diff = _mm_and_si128(_mm_xor_si128(va, vb), mask128);
        _mm_storeu_si128((__m128i *)(pa + off), _mm_xor_si128(va, diff));
        _mm_storeu_si128((__m128i *)(pb + off), _mm_xor_si128(vb, diff));
        off += 16u;
    }
#endif

#if HD_AVX2_CMOV
    enum { HD_CAND_SWAP_U64_CHUNKS = (HD_INDEX_ENTRY_SIZE % 16u) / 8u };
#else
    enum { HD_CAND_SWAP_U64_CHUNKS = HD_INDEX_ENTRY_SIZE / 8u };
#endif
    for (size_t chunk = 0; chunk < HD_CAND_SWAP_U64_CHUNKS; chunk++) {
        uint64_t va, vb;
        __builtin_memcpy(&va, pa + off, sizeof(va));
        __builtin_memcpy(&vb, pb + off, sizeof(vb));
        uint64_t diff = (va ^ vb) & m;
        va ^= diff;
        vb ^= diff;
        __builtin_memcpy(pa + off, &va, sizeof(va));
        __builtin_memcpy(pb + off, &vb, sizeof(vb));
        off += 8u;
    }
    enum { HD_CAND_SWAP_BYTE_TAIL = HD_INDEX_ENTRY_SIZE % 8u };
    const uint8_t bmask = (uint8_t)m;
    for (size_t k = 0; k < HD_CAND_SWAP_BYTE_TAIL; k++) {
        uint8_t diff = (uint8_t)((pa[off + k] ^ pb[off + k]) & bmask);
        pa[off + k] ^= diff;
        pb[off + k] ^= diff;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* !HD_NO_CMOV -- close doubly-oblivious primitive block */

#endif /* HD_OBLIVIOUS_H */
