/* package A: setup-only ABI v2. H3FF itself remains unversioned. */
#ifndef H3Y_SETUP_A_H
#define H3Y_SETUP_A_H
struct APlan {
    uint32_t version, S, n, D, L, N, C, alpha, split, U, cohorts, ntops, epoch, lockstep;
    uint32_t rr, threshold, windows, occupied, dir, dirs, list, lists, next, limit, bump, stamps;
    uint32_t total; /* allocator input; n is the ceil(total/S) layout bound */
};
static_assert(sizeof(APlan) == 27u * 4u, "setup admission ABI");
#ifndef H3Y_SETUP_A_ABI_ONLY
static int a_admit(const uint32_t *, uint32_t);
struct AControl { bool ok; AControl(); ~AControl(); };
static void a_alloc(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                    uint8_t *, uint64_t, uint8_t *, uint64_t, uint8_t *, uint64_t);
static void a_alloc_done(uint32_t);
static void a_load(uint32_t);
static void a_loaded(uint32_t);
static void a_rinit(uint32_t, uint8_t *, uint64_t, uint64_t, uint32_t);
static void a_rready(uint32_t);
static void a_payload(uint32_t, uint32_t, uint8_t *, uint64_t);
static void a_payready();
#endif /* private enclave/native adapters */
#endif
