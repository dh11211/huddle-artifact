/* record format (code blocks have a separate layout). Include after the
 * integer/memory declarations and hd_cmov_u32, before any record producer. */
#ifndef H3X_RECORD_PQ_INC
#define H3X_RECORD_PQ_INC
#define F_REC 921u
#define F_VOFF 24u
#define F_COFF 792u
#define F_PQ_M 48u
#define F_PQ_BYTES 24u
#ifndef EMB
#define EMB 768u
#endif
static_assert(24u <= F_VOFF, "h3x: header ends before vector");
static_assert(F_VOFF + EMB <= F_COFF, "h3x: vector before PQ code");
static_assert(F_COFF + F_PQ_BYTES <= F_REC, "h3x: code fits record");
static int16_t g_pq_cb[F_PQ_M][16][16];
static bool g_pq_ready;
/* Public init only, serialized by the H3F lifecycle claim. xorshift64,
 * unsigned wraparound, seed below; centroid = (next % 255) - 127 in m,k,d
 * order. A test-loaded codebook prevents the default from replacing it. */
static void pq_init(void) {
    if (g_pq_ready) return;
    uint64_t x = 0x4a33785051434231ull;
    for (uint32_t m = 0; m < F_PQ_M; m++)
        for (uint32_t k = 0; k < 16u; k++)
            for (uint32_t d = 0; d < 16u; d++) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                g_pq_cb[m][k][d] = (int16_t)((int32_t)(x % 255u) - 127);
            }
    g_pq_ready = true;
}
/* Exact integer squared L2, no float, normalization or saturation. v is
 * signed int8 (including -128); centroids are int16 restricted to [-127,127].
 * int32 distance <= 16*255^2 = 1040400. Scan all centroids in ascending k;
 * strict improvement chooses the lowest k on ties. All addresses/loops are
 * public; both secret selections use the production CMOV primitive.
 * Faiss packing: even m low nibble, odd m high nibble. */
static void pq_encode(const int8_t *v, uint8_t *code24) {
    memset(code24, 0, F_PQ_BYTES);
    for (uint32_t m = 0; m < F_PQ_M; m++) {
        uint32_t best = 0xffffffffu, index = 0;
        for (uint32_t k = 0; k < 16u; k++) {
            int32_t dist = 0;
            for (uint32_t d = 0; d < 16u; d++) {
                int32_t delta = (int32_t)v[16u * m + d] - (int32_t)g_pq_cb[m][k][d];
                dist += delta * delta;
            }
            uint64_t take = (uint32_t)dist < best;
            hd_cmov_u32(take, &best, (uint32_t)dist);
            hd_cmov_u32(take, &index, k);
        }
        code24[m / 2u] |= (uint8_t)(index << (4u * (m & 1u)));
    }
}
static void rec_seal_code(uint8_t *rec) {
    if (!g_pq_ready) abort();   /* a record sealed before the codebook exists is a fault, never a zero code */
    pq_encode((const int8_t *)(rec + F_VOFF), rec + F_COFF);
    memset(rec + F_COFF + F_PQ_BYTES, 0, F_REC - F_COFF - F_PQ_BYTES);
}
/* m is the public lane-loop index; PM remains 50, with two zero nibbles. */
static uint32_t rec_lane_nibble(const uint8_t *rec, uint32_t m) {
    return m < F_PQ_M ? (rec[F_COFF + m / 2u] >> (4u * (m & 1u))) & 15u : 0u;
}
static void t_code_of(const uint8_t *rec, uint8_t *code) {
    memcpy(code, rec + F_COFF, F_PQ_BYTES);
    code[F_PQ_BYTES] = 0;
}
#endif
