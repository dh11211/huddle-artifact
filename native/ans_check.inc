/* native check: a whole query's answer, made by its steps, and the per-boundary answer records.
 * Included by native.cpp after h3f.inc.
 * A query: the directory read (with g_old inside a boundary), the run's records, every worker's R scan of the live bank, then each R hit's
 * payload through the live g_pid. Its answer is the sorted list of (q, hash of the record past its 8-byte header) over the entity's live
 * records. ORAM, directory and event counters are restored, so the checks change no reported count. */
typedef std::vector<std::pair<uint32_t, uint64_t>> Ans;
static uint64_t ans_hash(const uint8_t *r) { uint64_t h = 1469598103934665603ull; for (uint32_t i = 8; i < 921; i++) { h ^= r[i]; h *= 1099511628211ull; } return h; }
static Ans ans_query(uint32_t e, uint32_t *nr = nullptr) {
    uint64_t sb = g_blockops, sd = g_f.dirops, sw = g_wrops, srd = g_rdops, sp = g_payops; FILE *sev = g_ev; g_ev = NULL;
    Ans a; uint32_t o[4], S = g_f.S, F = g_f.F, hitsr = 0;
    if (ecall_f_qdir(e, o)) { printf("H3Y_FAIL query refused e=%u\n", e); exit(9); }
    uint32_t start = g_q.start, p = g_q.p;
    auto need = [](bool ok, const char *w) { if (!ok) { printf("H3Y_FAIL step %s refused\n", w); exit(9); } };
    { FQStep v(FQ_VEC, 0u); need(v.ok, "vector"); }
    for (uint32_t b = 0; b < S; b++) {
        FQStep s(g_q.tt ? FQ_TC : FQ_ENT, b); need(s.ok, "read");
        if (b == 0) for (uint32_t q = 0; q < p; q++) {
            uint8_t r[921]; f_read_one(start + q, r); uint32_t ee, qq, mk; memcpy(&ee, r + 8, 4); memcpy(&qq, r + 12, 4); memcpy(&mk, r + 16, 4);
            if (ee == e && mk != F_TOMBMARK) a.push_back({qq, ans_hash(r)});
        }
    }
    std::vector<uint32_t> hits;
    for (uint32_t b = 0; b < S; b++) {
        FQStep s(FQ_R, b); need(s.ok, "R scan");
        uint32_t bk = f_live_bank();                       /* the scan's bank, as the enclave's wrapper takes it */
        for (uint32_t c = g_nch * b / S; c < g_nch * (b + 1u) / S; c++) {
            nb_get(bk, c, b);                              /* opens at the bank's current version; worker b's buffer is reused */
            for (uint32_t j = 0; j < NPER; j++) if (c * NPER + j < F && g_wbuf[b][j] == e) hits.push_back(c * NPER + j);
        }
    }
    if (g_q.tt) for (uint32_t b = 0; b < S; b++) { FQStep s(FQ_TF, b); need(s.ok, "second fetch"); }
    {   FQStep f(FQ_FETCH, 0u); need(f.ok, "fetch");   /* the fetch, then the merge, which ends the query */
        const uint32_t *pidv = g_pid[f_live_bank()];
        for (uint32_t x : hits) {
            uint8_t r[921]; f_pay_read(pidv[x], r); uint32_t ee, qq; memcpy(&ee, r + 8, 4); memcpy(&qq, r + 12, 4);
            if (ee != e) HD_FATAL("h3u_payload_mismatch");
            a.push_back({qq, ans_hash(r)}); hitsr++;
        }
    }
    { FQStep m(FQ_MERGE, 0u); need(m.ok, "merge"); f_q_close(1u); }
    std::sort(a.begin(), a.end());
    g_blockops = sb; g_f.dirops = sd; g_wrops = sw; g_rdops = srd; g_payops = sp; g_ev = sev;
    if (nr) *nr = hitsr;
    return a;
}
static uint64_t ans_digest(const Ans &a) { uint64_t h = 1469598103934665603ull; for (auto &x : a) { h ^= x.first; h *= 1099511628211ull; h ^= x.second; h *= 1099511628211ull; } return h; }
/* every entity's answer, and the digest of all of them in entity order */
static uint64_t ans_all(std::vector<Ans> &out, std::vector<uint32_t> *withr = nullptr) {
    uint32_t nU = g_f.nU; out.assign(nU, Ans()); uint64_t h = 1469598103934665603ull;
    if (withr) withr->clear();
    for (uint32_t e = 0; e < nU; e++) { uint32_t nr = 0; out[e] = ans_query(e, &nr); h ^= ans_digest(out[e]) + e; h *= 1099511628211ull; if (withr && nr) withr->push_back(e); }
    return h;
}
static FILE *g_ansf;                                      /* H3Y_ANS: one line per boundary, "B k pre post" (digests of every answer) */
