#include <immintrin.h>
/*
 * hd_circuit_oram.cpp — Circuit ORAM implementation for Huddle Data ORAM.
 * Based on ZeroTrace (Wang et al., CCS 2015).
 *
 * Conventions:
 *   - Leaf labels: 0-based [0, N-1], N = 2^D.
 *   - Tree nodes: 0-indexed BFS. Root = 0, leaves = [N-1, 2N-2].
 *   - Eviction levels: 0 = stash, 1 = root, ..., D+1 = leaf.
 *   - Path buffer: (D+1) buckets x Z blocks, stored root-first.
 *   - deepest/target arrays: D+2 entries (indices 0..D+1).
 */

#include "hd_circuit_oram.h"
#include "hd_crypto.h"
#include "hd_oblivious.h"
#include "hd_fatal.h"
#include "hd_rand.h"
#include "hd_bandwidth.h"
#ifdef H3B_TRACE
void h3b_trace(uint16_t tree, uint32_t node, uint32_t rw);
#endif
#include "sgx_trts.h"
#include <string.h>
#include <stdio.h>

#if defined(ABL_NO_GCM) || defined(RB_NO_GCM)
#include <emmintrin.h>
/* Plain 16-byte SSE copy.  The SDK memcpy is pathological for misaligned stores into
 * host memory (measured 350 us per 3.7 KB), which would swamp the ablation. */
static inline void abl_copy(void *d, const void *s, size_t n) {
    uint8_t *dp = (uint8_t *)d; const uint8_t *sp = (const uint8_t *)s;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm_storeu_si128((__m128i *)(dp + i), _mm_loadu_si128((const __m128i *)(sp + i)));
        __asm__ __volatile__("" ::: "memory");
    }
    for (; i < n; i++) dp[i] = sp[i];
}
#endif
#ifndef HD_DUMMY_ID
#define HD_DUMMY_ID 0xFFFFFFFF
#endif


/* --- Internal helpers --- */

/* safe unaligned uint32_t CMOV */
static inline void cmov_field_u32(uint64_t cond, uint8_t *field, uint32_t val) {
    uint32_t cur;
    memcpy(&cur, field, 4);
    hd_cmov_u32(cond, &cur, val);
    memcpy(field, &cur, 4);
}

/* bit reversal for deterministic eviction schedule */
static uint32_t reverse_bits_topk(uint32_t n, uint32_t k) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < k; i++) {
        r = (r << 1) | (n & 1);
        n >>= 1;
    }
    return r;
}

static inline uint8_t *path_block(HdCoramState *st, uint32_t depth, uint32_t slot) {
    return st->path_buf + ((uint32_t)(depth * st->Z + slot)) * st->block_stride;
}

/* --- Node I/O: encrypt/decrypt single tree node.
 *     AAD = tree_id(2B) + node_index(4B). --- */

static void read_node(HdCoramState *st, uint32_t node_idx, uint8_t *pt_out) {
#ifdef H3B_TRACE
    h3b_trace(st->tree_id, node_idx, 0);
#endif
    uint8_t *ct = st->tree_storage + (uint64_t)node_idx * st->node_ct_size;
#ifdef ABL_NO_GCM
    abl_copy(pt_out, ct + HD_IV_SIZE, st->node_pt_size);
    return;
#endif
    uint8_t aad[14];
    uint32_t aad_len=6;
    memcpy(aad, &st->tree_id, 2);
    memcpy(aad + 2, &node_idx, 4);
#ifdef FIX_FRESHNESS
    memcpy(aad+6, &st->versions[node_idx], 8); aad_len=14;
#endif
    sgx_status_t rc = hd_decrypt_node_ipp(
                          (IppsAES_GCMState *)st->ipp_state,
                          ct, st->node_pt_size,
                          pt_out, aad, aad_len);
    if (rc != SGX_SUCCESS) {
        char _buf[128];
        snprintf(_buf, sizeof(_buf),
            "[FATAL] read_node_mac ni=%u tid=%u rc=0x%x",
            node_idx, (unsigned)st->tree_id, (unsigned)rc);
        HD_FATAL_MSG(_buf);
    }
}

static void write_node(HdCoramState *st, uint32_t node_idx, const uint8_t *pt_in) {
#ifdef H3B_TRACE
    h3b_trace(st->tree_id, node_idx, 1);
#endif
    uint8_t *ct = st->tree_storage + (uint64_t)node_idx * st->node_ct_size;
#ifdef ABL_NO_GCM
#ifndef ABL_NO_RAND
    sgx_read_rand(ct, HD_IV_SIZE);
#endif
    abl_copy(ct + HD_IV_SIZE, pt_in, st->node_pt_size);
    return;
#endif
    uint8_t aad[14];
    uint32_t aad_len=6;
    memcpy(aad, &st->tree_id, 2);
    memcpy(aad + 2, &node_idx, 4);
#ifdef FIX_IV
    uint64_t version=hd_next_version(&st->versions[node_idx]);
#ifdef FIX_FRESHNESS
    memcpy(aad+6, &version, 8); aad_len=14;
#endif
    sgx_status_t rc = hd_encrypt_node_counter_ipp(
        (IppsAES_GCMState *)st->ipp_state, pt_in, st->node_pt_size,
        ct, aad, aad_len, node_idx, version);
#else
    sgx_status_t rc = hd_encrypt_node_ipp(
                          (IppsAES_GCMState *)st->ipp_state,
                          pt_in, st->node_pt_size, ct, aad, aad_len);
#endif
    if (rc != SGX_SUCCESS) {
        char _buf[128];
        snprintf(_buf, sizeof(_buf),
            "[FATAL] write_node_enc ni=%u tid=%u rc=0x%x",
            node_idx, (unsigned)st->tree_id, (unsigned)rc);
        HD_FATAL_MSG(_buf);
    }
}

/* --- Merkle integrity layer ---
 *
 * Per-shard Merkle tree mirroring the (2N-1)-node BFS tree.  Every
 * ORAM node's ciphertext is bound to its own Merkle entry, so the
 * root pins the version of every node -- leaf and internal alike.
 * Without that, a same-position rollback of an internal bucket
 * (a previously-valid ciphertext of an internal node, replayed
 * into its own position) is invisible to AES-GCM (the tag still
 * verifies under the unchanged AAD) and invisible to a leaf-only
 * Merkle tree (no leaf hash changes), leaving the very gap the
 * integrity layer exists to close.
 *
 * Layout (merkle_storage indexed identically to tree_storage):
 *   for i in [N-1, 2N-2]:
 *       merkle_storage[i] = SHA-256(tree_storage[i])
 *     -- CORAM leaves have no children; the entry binds the leaf
 *        ciphertext alone (the node_ct_size [IV|ct|tag] bytes).
 *   for i in [0, N-2]:
 *       merkle_storage[i] = SHA-256(tree_storage[i]
 *                                || merkle_storage[2i+1]
 *                                || merkle_storage[2i+2])
 *     -- each CORAM internal node's entry binds its own ciphertext
 *        and both children's Merkle entries.  Every ciphertext in
 *        the tree thus contributes to the root.
 *
 * st->merkle_root is the in-enclave anchor (a copy of
 * merkle_storage[0]).  Every fetch_path recomputes the leaf-to-root
 * hash from the just-read path's ciphertexts (path leaf and every
 * path ancestor) plus the sibling hashes pulled from merkle_storage;
 * on a mismatch with merkle_root the read FATALs distinctly from the
 * AES-GCM tag FATAL.
 *
 * Address pattern: every Merkle access (build, verify, update) is a
 * deterministic function of public geometry -- N, D, and the public
 * leaf path.  No data-dependent branch count, no secret-indexed
 * memory access.  The only secret-derived datum is the final 32-byte
 * compare against merkle_root, folded into a single XOR-accumulate
 * to mirror the constant-time GCM tag compare in
 * hd_decrypt_node_ipp. */

#define CORAM_MERKLE_HASH_SIZE 32u

static inline uint8_t *merkle_slot(HdCoramState *st, uint32_t node_idx) {
    return st->merkle_storage
         + (uint64_t)node_idx * CORAM_MERKLE_HASH_SIZE;
}

static inline void merkle_fatal(const char *site, uint32_t a, uint32_t b,
                                sgx_status_t rc) {
    char _buf[160];
    snprintf(_buf, sizeof(_buf),
        "[FATAL] coram_merkle_%s a=%u b=%u rc=0x%x",
        site, a, b, (unsigned)rc);
    HD_FATAL_MSG(_buf);
}

static inline void merkle_hash_leaf(HdCoramState *st, uint32_t node_idx) {
    sgx_status_t rc = sgx_sha256_msg(
        st->tree_storage + (uint64_t)node_idx * st->node_ct_size,
        st->node_ct_size,
        (sgx_sha256_hash_t *)merkle_slot(st, node_idx));
    if (rc != SGX_SUCCESS) merkle_fatal("hash_leaf", node_idx, 0, rc);
}

/* Streaming SHA-256 of [tree_storage[node_idx]] [left_h] [right_h]
 * into out_32.  Streaming avoids a variable-length stack buffer for
 * the concatenation (node_ct_size + 64 bytes, up to ~3.8 KB at the
 * production HD_DATA_BLOCK_SIZE). */
static inline void merkle_hash_inner_into(HdCoramState *st,
                                          uint32_t node_idx,
                                          const uint8_t *left_h,
                                          const uint8_t *right_h,
                                          uint8_t *out_32)
{
    sgx_sha_state_handle_t sha = NULL;
    sgx_status_t rc = sgx_sha256_init(&sha);
    if (rc != SGX_SUCCESS) merkle_fatal("init", node_idx, 0, rc);

    rc = sgx_sha256_update(
        st->tree_storage + (uint64_t)node_idx * st->node_ct_size,
        st->node_ct_size, sha);
    if (rc != SGX_SUCCESS) { sgx_sha256_close(sha);
        merkle_fatal("upd_ct", node_idx, 0, rc); }

    rc = sgx_sha256_update(left_h, CORAM_MERKLE_HASH_SIZE, sha);
    if (rc != SGX_SUCCESS) { sgx_sha256_close(sha);
        merkle_fatal("upd_l", node_idx, 0, rc); }

    rc = sgx_sha256_update(right_h, CORAM_MERKLE_HASH_SIZE, sha);
    if (rc != SGX_SUCCESS) { sgx_sha256_close(sha);
        merkle_fatal("upd_r", node_idx, 0, rc); }

    rc = sgx_sha256_get_hash(sha, (sgx_sha256_hash_t *)out_32);
    sgx_sha256_close(sha);
    if (rc != SGX_SUCCESS) merkle_fatal("get", node_idx, 0, rc);
}

static inline void merkle_hash_inner(HdCoramState *st, uint32_t node_idx) {
    uint32_t left  = 2u * node_idx + 1u;
    uint32_t right = 2u * node_idx + 2u;
    merkle_hash_inner_into(st, node_idx,
                           merkle_slot(st, left),
                           merkle_slot(st, right),
                           merkle_slot(st, node_idx));
}

/* Recompute the path's leaf-to-root chain from the just-read
 * tree_storage ciphertexts (path leaf and every path ancestor) and
 * the sibling hashes in merkle_storage, then constant-time compare
 * the resulting root against the EPC anchor.  Loop count and
 * addresses are functions of leaf, D, level only; the final compare
 * is the only data-dependent step. */
static void verify_path_merkle(HdCoramState *st, uint32_t leaf) {
#if defined(ABL_NO_MERKLE) || defined(FIX_FRESHNESS)
    (void)st; (void)leaf; return;
#endif
    uint32_t D  = st->D;
    uint32_t ni = coram_path_node(leaf, D, D);
    uint8_t h[CORAM_MERKLE_HASH_SIZE];

    /* Path leaf: CORAM leaves have no children, so the entry binds
     * only the leaf ciphertext. */
    sgx_status_t rc = sgx_sha256_msg(
        st->tree_storage + (uint64_t)ni * st->node_ct_size,
        st->node_ct_size,
        (sgx_sha256_hash_t *)h);
    if (rc != SGX_SUCCESS) merkle_fatal("verify_hash", ni, leaf, rc);

    while (ni != 0u) {
        uint32_t parent = (ni - 1u) / 2u;
        uint32_t left   = 2u * parent + 1u;
        uint32_t right  = 2u * parent + 2u;
        uint32_t sib    = (ni == left) ? right : left;
        uint8_t next_h[CORAM_MERKLE_HASH_SIZE];
        if (ni == left) {
            merkle_hash_inner_into(st, parent,
                                   h, merkle_slot(st, sib), next_h);
        } else {
            merkle_hash_inner_into(st, parent,
                                   merkle_slot(st, sib), h, next_h);
        }
        memcpy(h, next_h, CORAM_MERKLE_HASH_SIZE);
        ni = parent;
    }

    uint8_t diff = 0;
    for (uint32_t j = 0u; j < CORAM_MERKLE_HASH_SIZE; j++) {
        diff |= (uint8_t)(h[j] ^ st->merkle_root[j]);
    }
    if (diff != 0) {
        char _buf[160];
        snprintf(_buf, sizeof(_buf),
            "[FATAL] coram_merkle_mismatch leaf=%u tid=%u D=%u N=%u",
            leaf, (unsigned)st->tree_id, st->D, st->N);
        HD_FATAL_MSG(_buf);
    }
}

/* After upload_path re-encrypts the D+1 path nodes, rehash the path
 * leaf-level ciphertext, then walk up rehashing each ancestor's
 * Merkle entry from its own (newly re-encrypted) ciphertext and its
 * two children's Merkle entries -- one on path (just updated), one
 * the untouched sibling.  Loop count and addresses are functions of
 * leaf, D, level only. */
static void update_path_merkle(HdCoramState *st, uint32_t leaf) {
#if defined(ABL_NO_MERKLE) || defined(FIX_FRESHNESS)
    (void)st; (void)leaf; return;
#endif
    uint32_t D  = st->D;
    uint32_t ni = coram_path_node(leaf, D, D);

    merkle_hash_leaf(st, ni);

    while (ni != 0u) {
        uint32_t parent = (ni - 1u) / 2u;
        merkle_hash_inner(st, parent);
        ni = parent;
    }

    memcpy(st->merkle_root, merkle_slot(st, 0u), CORAM_MERKLE_HASH_SIZE);
}

/* --- Path I/O --- */

static void fetch_path(HdCoramState *st, uint32_t leaf) {
    for (uint32_t d = 0; d <= st->D; d++) {
        uint32_t ni = coram_path_node(leaf, st->D, d);
        read_node(st, ni, path_block(st, d, 0));
    }
    verify_path_merkle(st, leaf);
}

static void upload_path(HdCoramState *st, uint32_t leaf) {
    for (uint32_t d = 0; d <= st->D; d++) {
        uint32_t ni = coram_path_node(leaf, st->D, d);
        write_node(st, ni, path_block(st, d, 0));
    }
    update_path_merkle(st, leaf);
}

/* Oblivious posmap scan: return old leaf, write new leaf. Touches every entry
 * up to st->posmap_n (default st->N; sharded ORAM overrides to the global
 * vid ceiling so a shared posmap across W shards can still be scanned
 * obliviously). */
static void posmap_scan(HdCoramState *st, uint32_t block_id,
                        uint32_t new_leaf, uint32_t *old_leaf) {
#ifdef ABL_POSMAP_DIRECT
    *old_leaf = st->posmap[block_id];
    st->posmap[block_id] = new_leaf;
    return;
#endif
    *old_leaf = 0;
    for (uint32_t i = 0; i < st->posmap_n; i++) {
        uint64_t match = hd_cmp_eq((uint64_t)i, (uint64_t)block_id);
        hd_cmov_u32(match, old_leaf, st->posmap[i]);
        hd_cmov_u32(match, &st->posmap[i], new_leaf);
    }
}

/* Insert serialized block into first empty stash slot. Full CMOV scan.
 * Returns 1 if a real block was written, 0 for dummy/no-space. */
static uint32_t stash_insert(HdCoramState *st, const uint8_t *block) {
    uint32_t written = 0;
    uint32_t blk_id = coram_get_id(block);

    for (uint32_t k = 0; k < st->stash_cap; k++) {
        uint8_t *slot = st->stash + k * st->block_stride;
        uint32_t slot_id = coram_get_id(slot);

        uint64_t is_empty = hd_cmp_eq((uint64_t)slot_id, (uint64_t)HD_DUMMY_ID);
        uint64_t not_written = hd_cmp_eq((uint64_t)written, 0);
        uint64_t not_dummy_blk = hd_cmp_ne((uint64_t)blk_id, (uint64_t)HD_DUMMY_ID);
        uint64_t flag = is_empty & not_written & not_dummy_blk;

        hd_cmov_buf(flag, slot, block, st->block_stride);
        hd_cmov_u32(flag, &written, 1);
    }

    return written;
}

/* Oblivious deepest reachable level for block with leaf bl on path to ev_leaf.
 * Returns eviction level (1=root, D+1=leaf), 0 if unreachable. */
static uint32_t compute_reach(uint32_t bl, uint32_t ev_leaf, uint32_t D) {
    uint32_t reach = 0;
    for (uint32_t d = 0; d <= D; d++) {
        uint32_t shift = D - d;
        uint64_t match = hd_cmp_eq((uint64_t)(bl >> shift),
                                    (uint64_t)(ev_leaf >> shift));
        hd_cmov_u32(match, &reach, d + 1);
    }
    return reach;
}

/* --- Circuit ORAM eviction (Wang et al. CCS 2015) --- */

/* prepare_deepest: root-to-leaf scan.
 * deepest[i] = source level of the deepest block in levels 0..i-1
 * that can reside at level i or deeper. -1 if none. */
static void prepare_deepest(HdCoramState *st, uint32_t ev_leaf) {
    int32_t goal = -1;
    int32_t src  = -1;
    uint32_t D = st->D;

    for (uint32_t i = 0; i < D + 2; i++) {
        st->deepest[i] = (uint32_t)-1;
        st->deepest_pos[i] = -1;
    }

    for (uint32_t i = 0; i < D + 2; i++) {

        if (i > 0) {
            uint64_t flag_set = hd_cmp_ge((int64_t)goal, (int64_t)i);
            hd_cmov_u32(flag_set, &st->deepest[i], (uint32_t)src);

            uint64_t flag_reset = hd_cmp_eq((uint64_t)(uint32_t)goal,
                                             (uint64_t)(uint32_t)i);
            uint32_t neg1 = (uint32_t)-1;
            hd_cmov_u32(flag_reset, (uint32_t*)&src, neg1);
            hd_cmov_u32(flag_reset, (uint32_t*)&goal, neg1);
        }

        if (i == 0) {
            /* scan stash */
            for (uint32_t k = 0; k < st->stash_cap; k++) {
                uint8_t *blk = st->stash + k * st->block_stride;
                uint32_t bl   = coram_get_leaf(blk);
                uint32_t b_id = coram_get_id(blk);

                uint64_t not_dummy = hd_cmp_ne((uint64_t)b_id,
                                                (uint64_t)HD_DUMMY_ID);
                uint32_t reach = compute_reach(bl, ev_leaf, D);

                uint64_t deeper_than_goal =
                    hd_cmp_ge((int64_t)(int32_t)reach,
                               (int64_t)(int32_t)goal + 1);
                uint64_t deeper_than_level =
                    hd_cmp_ge((int64_t)(int32_t)reach, (int64_t)1);
                uint64_t flag = not_dummy & deeper_than_goal & deeper_than_level;

                hd_cmov_u32(flag, (uint32_t*)&src, 0);
                hd_cmov_u32(flag, (uint32_t*)&goal, reach);
                hd_cmov_u32(flag, (uint32_t*)&st->deepest_pos[0], k);
            }
        } else {
            /* scan path bucket at depth (i-1) */
            uint32_t depth = i - 1;
            for (uint32_t k = 0; k < st->Z; k++) {
                uint8_t *blk = path_block(st, depth, k);
                uint32_t bl   = coram_get_leaf(blk);
                uint32_t b_id = coram_get_id(blk);

                uint64_t not_dummy = hd_cmp_ne((uint64_t)b_id,
                                                (uint64_t)HD_DUMMY_ID);
                uint32_t reach = compute_reach(bl, ev_leaf, D);

                uint64_t deeper_than_goal =
                    hd_cmp_ge((int64_t)(int32_t)reach,
                               (int64_t)(int32_t)goal + 1);
                uint64_t deeper_than_level =
                    hd_cmp_ge((int64_t)(int32_t)reach,
                               (int64_t)(int32_t)i + 1);
                uint64_t flag = not_dummy & deeper_than_goal & deeper_than_level;

                hd_cmov_u32(flag, (uint32_t*)&src, i);
                hd_cmov_u32(flag, (uint32_t*)&goal, reach);
                hd_cmov_u32(flag, (uint32_t*)&st->deepest_pos[i], k);
            }
        }
    }

    st->deepest[0] = (uint32_t)-1;
}

/* prepare_target: leaf-to-root scan.
 * target[i] = destination level where deepest[i]'s block should go. -1 if none. */
static void prepare_target(HdCoramState *st, uint32_t ev_leaf) {
    int32_t src  = -1;
    int32_t dest = -1;
    uint32_t D = st->D;

    for (uint32_t i = 0; i < D + 2; i++) {
        st->target[i] = (uint32_t)-1;
        st->target_pos[i] = -1;
    }

    for (int32_t ii = (int32_t)(D + 1); ii >= 0; ii--) {
        uint32_t i = (uint32_t)ii;

        uint64_t flag_at_src = hd_cmp_eq((uint64_t)(uint32_t)src,
                                          (uint64_t)i);
        hd_cmov_u32(flag_at_src, &st->target[i], (uint32_t)dest);
        uint32_t neg1 = (uint32_t)-1;
        hd_cmov_u32(flag_at_src, (uint32_t*)&dest, neg1);
        hd_cmov_u32(flag_at_src, (uint32_t*)&src, neg1);

        if (i > 0) {
            uint32_t depth = i - 1;
            uint32_t has_empty = 0;
            uint32_t tpos_set = 0;

            for (uint32_t k = 0; k < st->Z; k++) {
                uint8_t *blk = path_block(st, depth, k);
                uint32_t b_id = coram_get_id(blk);
                uint64_t is_dummy = hd_cmp_eq((uint64_t)b_id,
                                               (uint64_t)HD_DUMMY_ID);
                has_empty |= (uint32_t)is_dummy;

                uint64_t first_empty = is_dummy
                    & hd_cmp_eq((uint64_t)tpos_set, 0);
                hd_cmov_u32(first_empty, (uint32_t*)&st->target_pos[i], k);
                hd_cmov_u32(first_empty, &tpos_set, 1);
            }

            uint64_t dest_free = hd_cmp_eq((uint64_t)(uint32_t)dest,
                                            (uint64_t)(uint32_t)-1);
            uint64_t has_room = hd_cmp_ne((uint64_t)has_empty, 0);
            uint64_t has_src  = hd_cmp_ne((uint64_t)st->deepest[i],
                                           (uint64_t)(uint32_t)-1);
            uint64_t flag_assign = dest_free & has_room & has_src;

            hd_cmov_u32(flag_assign, (uint32_t*)&src, st->deepest[i]);
            hd_cmov_u32(flag_assign, (uint32_t*)&dest, i);
        }
    }
}

/* evict_once: single eviction pass root-to-leaf.
 * Carries one block at a time from source to destination using a hold register.
 * Based on ZeroTrace EvictOnceFast. */
static void evict_once(HdCoramState *st, uint32_t ev_leaf) {
    int32_t hold = -1;
    int32_t dest = -1;
    uint32_t write_flag = 0;
    uint32_t D = st->D;
    uint32_t bs = st->block_stride;

    memset(st->hold_block, 0, bs);
    memset(st->write_block, 0, bs);
    coram_set_id(st->hold_block, HD_DUMMY_ID);
    coram_set_id(st->write_block, HD_DUMMY_ID);

    for (uint32_t i = 0; i < D + 2; i++) {

        /* A: if holding a block and reached destination, prepare to write */
        uint64_t flag_write = hd_cmp_ne((uint64_t)(uint32_t)hold,
                                         (uint64_t)(uint32_t)-1)
                            & hd_cmp_eq((uint64_t)i, (uint64_t)(uint32_t)dest);
        hd_cmov_buf(flag_write, st->write_block, st->hold_block, bs);
        uint32_t neg1 = (uint32_t)-1;
        hd_cmov_u32(flag_write, (uint32_t*)&hold, neg1);
        hd_cmov_u32(flag_write, (uint32_t*)&dest, neg1);
        hd_cmov_u32(flag_write, &write_flag, 1);

        /* B: pick up block from this level */
        if (i == 0) {
            for (uint32_t k = 0; k < st->stash_cap; k++) {
                uint8_t *blk = st->stash + k * bs;
                uint32_t b_id = coram_get_id(blk);

                uint64_t flag_pick =
                    hd_cmp_eq((uint64_t)k,
                               (uint64_t)(uint32_t)st->deepest_pos[0])
                  & hd_cmp_ne((uint64_t)st->target[0], (uint64_t)(uint32_t)-1)
                  & hd_cmp_ne((uint64_t)b_id, (uint64_t)HD_DUMMY_ID);

                hd_cmov_buf(flag_pick, st->hold_block, blk, bs);
                cmov_field_u32(flag_pick, blk + CORAM_ID_OFF, HD_DUMMY_ID);
                hd_cmov_u32(flag_pick, (uint32_t*)&dest, st->target[0]);
                hd_cmov_u32(flag_pick, (uint32_t*)&hold, st->target[0]);
            }
        } else {
            uint32_t depth = i - 1;
            for (uint32_t k = 0; k < st->Z; k++) {
                uint8_t *blk = path_block(st, depth, k);

                uint64_t flag_pick =
                    hd_cmp_eq((uint64_t)k,
                               (uint64_t)(uint32_t)st->deepest_pos[i])
                  & hd_cmp_eq((uint64_t)(uint32_t)hold, (uint64_t)(uint32_t)-1)
                  & hd_cmp_ne((uint64_t)st->target[i], (uint64_t)(uint32_t)-1);

                hd_cmov_buf(flag_pick, st->hold_block, blk, bs);
                cmov_field_u32(flag_pick, blk + CORAM_ID_OFF, HD_DUMMY_ID);
                hd_cmov_u32(flag_pick, (uint32_t*)&dest, st->target[i]);
                hd_cmov_u32(flag_pick, (uint32_t*)&hold, st->target[i]);
            }
        }

        /* C: update dest from target */
        uint64_t flag_t = hd_cmp_ne((uint64_t)st->target[i],
                                     (uint64_t)(uint32_t)-1);
        hd_cmov_u32(flag_t, (uint32_t*)&dest, st->target[i]);

        /* D: write block into empty slot at target_pos[i] */
        if (i > 0) {
            uint32_t depth = i - 1;
            for (int32_t k = (int32_t)(st->Z - 1); k >= 0; k--) {
                uint8_t *blk = path_block(st, depth, (uint32_t)k);

                uint64_t flag_w =
                    hd_cmp_ne((uint64_t)write_flag, 0)
                  & hd_cmp_eq((uint64_t)(uint32_t)k,
                               (uint64_t)(uint32_t)st->target_pos[i]);

                hd_cmov_buf(flag_w, blk, st->write_block, bs);
                hd_cmov_u32(flag_w, &write_flag, 0);
            }
        }
    }
}

/* Two deterministic eviction passes per access (Circuit ORAM §4.2).
 * Left path in left subtree, right path in right subtree.
 * Reverse-lexicographic schedule. */
static void eviction_routine(HdCoramState *st) {
    uint32_t D = st->D;
    uint32_t ac = st->evict_counter;

    uint32_t leaf_left  = reverse_bits_topk(ac, D);
    uint32_t leaf_right = reverse_bits_topk(ac + 1, D);

    st->evict_counter += 2;
    if (st->evict_counter >= st->N)
        st->evict_counter = 0;

    /* left eviction */
    fetch_path(st, leaf_left);
    for (uint32_t e = 0; e < D + 2; e++) {
        st->deepest_pos[e] = -1;
        st->target_pos[e]  = -1;
    }
#ifndef ABL_NO_EVICT_LOGIC
    prepare_deepest(st, leaf_left);
    prepare_target(st, leaf_left);
    evict_once(st, leaf_left);
#endif
    upload_path(st, leaf_left);

    /* right eviction */
    fetch_path(st, leaf_right);
    for (uint32_t e = 0; e < D + 2; e++) {
        st->deepest_pos[e] = -1;
        st->target_pos[e]  = -1;
    }
#ifndef ABL_NO_EVICT_LOGIC
    prepare_deepest(st, leaf_right);
    prepare_target(st, leaf_right);
    evict_once(st, leaf_right);
#endif
    upload_path(st, leaf_right);
}

/* --- Public API --- */

void hd_coram_init(HdCoramState *st) {
    st->block_stride = CORAM_META_SIZE + st->data_size;
    st->node_pt_size = st->Z * st->block_stride;
    st->node_ct_size = st->node_pt_size + HD_AUTH_OVERHEAD;

    st->D = 0;
    {
        uint32_t tmp = st->N;
        while (tmp > 1) { tmp >>= 1; st->D++; }
    }

    st->evict_counter = 0;
#ifdef STASH_HIST
    for (int i = 0; i < 65; i++) st->hist_pre[i] = st->hist_post[i] = 0;
#endif
#ifdef FIX_IV
    memset(st->versions, 0, (size_t)(2u*st->N-1u)*8u);
#endif
    st->tree_id = 0;          /* caller overrides if needed */
    st->posmap_n = st->N;     /* caller overrides if posmap is shared/wider */

    sgx_status_t _k = sgx_read_rand((uint8_t*)&st->key, sizeof(st->key));
    if (_k != SGX_SUCCESS) {
        char _buf[96];
        snprintf(_buf, sizeof(_buf),
            "[FATAL] coram_init sgx_read_rand rc=0x%x", (unsigned)_k);
        HD_FATAL_MSG(_buf);
    }

    /* Initialise the cached IPP AES-GCM state from the just-generated
     * key.  ippsAES_GCMGetSize returns the state size required by the
     * current IPP build; a runtime guard fires if it exceeds
     * HD_IPP_GCM_STATE_CAP, in which case the cap must be raised in
     * hd_params.h and the enclave rebuilt. */
    {
        int ipp_size = 0;
        IppStatus _rs = ippsAES_GCMGetSize(&ipp_size);
        if (_rs != ippStsNoErr
            || ipp_size <= 0
            || ipp_size > (int)HD_IPP_GCM_STATE_CAP) {
            char _buf[160];
            snprintf(_buf, sizeof(_buf),
                "[FATAL] coram_init ipp_gcm_size rc=%d size=%d cap=%u",
                (int)_rs, ipp_size, (unsigned)HD_IPP_GCM_STATE_CAP);
            HD_FATAL_MSG(_buf);
        }
        IppStatus _ri = ippsAES_GCMInit(
            (const Ipp8u *)&st->key,
            (int)sizeof(st->key),
            (IppsAES_GCMState *)st->ipp_state,
            ipp_size);
        if (_ri != ippStsNoErr) {
            char _buf[96];
            snprintf(_buf, sizeof(_buf),
                "[FATAL] coram_init ipp_gcm_init rc=%d", (int)_ri);
            HD_FATAL_MSG(_buf);
        }
    }

    /* zero stash (all dummy) */
    for (uint32_t k = 0; k < st->stash_cap; k++) {
        uint8_t *slot = st->stash + k * st->block_stride;
        memset(slot, 0, st->block_stride);
        coram_set_id(slot, HD_DUMMY_ID);
    }
}

void hd_coram_merkle_build(HdCoramState *st) {
#ifdef FIX_FRESHNESS
    (void)st; return;
#endif
    uint32_t N    = st->N;
    uint32_t total = 2u * N - 1u;
    uint32_t leaf_start = N - 1u;

    for (uint32_t i = leaf_start; i < total; i++) {
        merkle_hash_leaf(st, i);
    }
    if (leaf_start > 0u) {
        for (int32_t i = (int32_t)leaf_start - 1; i >= 0; i--) {
            merkle_hash_inner(st, (uint32_t)i);
        }
    }
    memcpy(st->merkle_root, merkle_slot(st, 0u), CORAM_MERKLE_HASH_SIZE);
}

void hd_coram_fill_dummy(HdCoramState *st) {
    /* build one plaintext node of Z dummy blocks */
    uint8_t *pt = st->path_buf;
    for (uint32_t k = 0; k < st->Z; k++) {
        uint8_t *blk = pt + k * st->block_stride;
        memset(blk, 0, st->block_stride);
        coram_set_id(blk, HD_DUMMY_ID);
        coram_set_leaf(blk, 0);
    }

    uint32_t total_nodes = 2 * st->N - 1;
    for (uint32_t i = 0; i < total_nodes; i++) {
        write_node(st, i, pt);
    }
}

void hd_coram_bulk_load_block(HdCoramState *st,
                               uint32_t block_id,
                               const uint8_t *data) {
    uint32_t leaf = hd_rand_u32_checked("coram_bulk_load_leaf");
    leaf &= (st->N - 1);
    st->posmap[block_id] = leaf;

    uint8_t *bucket_pt = st->path_buf;
    uint32_t Z = st->Z;
    uint32_t bs = st->block_stride;
    uint32_t D = st->D;

    int placed = 0;
    for (int level = (int)D; level >= 0; level--) {
        uint32_t ni = coram_path_node(leaf, D, (uint32_t)level);

        read_node(st, ni, bucket_pt);

        for (uint32_t z = 0; z < Z; z++) {
            uint8_t *blk = bucket_pt + z * bs;
            uint32_t cur_id = coram_get_id(blk);
            if (cur_id == HD_DUMMY_ID) {
                coram_set_id(blk, block_id);
                coram_set_leaf(blk, leaf);
                memcpy(coram_get_data(blk), data, st->data_size);
                placed = 1;
                break;
            }
        }

        if (placed) {
            write_node(st, ni, bucket_pt);
            break;
        }
    }

    if (!placed) {
        uint8_t *tmp = st->hold_block;
        coram_set_id(tmp, block_id);
        coram_set_leaf(tmp, leaf);
        memcpy(coram_get_data(tmp), data, st->data_size);
        uint32_t written = stash_insert(st, tmp);
        if (block_id != HD_DUMMY_ID && written == 0) {
            char _buf[256];
            snprintf(_buf, sizeof(_buf),
                "[FATAL] coram_stash_overflow site=bulk_load bid=%u leaf=%u stash=%u/%u N=%u D=%u Z=%u tid=%u evict=%u",
                block_id, leaf, hd_coram_stash_count(st), st->stash_cap,
                st->N, st->D, st->Z, (unsigned)st->tree_id,
                st->evict_counter);
            HD_FATAL_MSG(_buf);
        }
    }
}

void hd_coram_access(HdCoramState *st, uint32_t block_id, char op,
                      const uint8_t *data_in, uint8_t *data_out) {
    uint32_t new_leaf=hd_rand_u32_checked("coram_access_new_leaf") & (st->N-1u);
    uint32_t old_leaf;
    posmap_scan(st,block_id,new_leaf,&old_leaf);
    hd_coram_access_labels(st,block_id,op,data_in,data_out,old_leaf,new_leaf);
}

void hd_coram_access_labels(HdCoramState *st, uint32_t block_id, char op,
                      const uint8_t *data_in, uint8_t *data_out,
                             uint32_t old_leaf, uint32_t new_leaf) {
    uint32_t D  = st->D;
    uint32_t bs = st->block_stride;
    uint64_t path_bytes = (uint64_t)(D + 1u) * (uint64_t)st->node_ct_size;

    hd_bw_count_main(3u * path_bytes, 3u * path_bytes);

    /* 3. fetch path to old_leaf */
    fetch_path(st, old_leaf);

    /* 4. scan path + stash for block_id, mark found block dummy */
    memset(st->result_block, 0, bs);
    coram_set_id(st->result_block, HD_DUMMY_ID);
    uint32_t found_real = 0;

#ifndef ABL_NO_SCANS
    for (uint32_t d = 0; d <= D; d++) {
        for (uint32_t k = 0; k < st->Z; k++) {
            uint8_t *blk = path_block(st, d, k);
            uint32_t b_id = coram_get_id(blk);

            uint64_t match = hd_cmp_eq((uint64_t)b_id, (uint64_t)block_id);
            uint64_t real_match = match
                & hd_cmp_ne((uint64_t)b_id, (uint64_t)HD_DUMMY_ID);
            hd_cmov_buf(match, st->result_block, blk, bs);
            hd_cmov_u32(real_match, &found_real, 1);
            cmov_field_u32(match, blk + CORAM_ID_OFF, HD_DUMMY_ID);
        }
    }

    for (uint32_t k = 0; k < st->stash_cap; k++) {
        uint8_t *blk = st->stash + k * bs;
        uint32_t b_id = coram_get_id(blk);

        uint64_t match = hd_cmp_eq((uint64_t)b_id, (uint64_t)block_id)
                       & hd_cmp_ne((uint64_t)b_id, (uint64_t)HD_DUMMY_ID);
        hd_cmov_buf(match, st->result_block, blk, bs);
        hd_cmov_u32(match, &found_real, 1);
        cmov_field_u32(match, blk + CORAM_ID_OFF, HD_DUMMY_ID);
    }
#endif

#ifdef ABL_NO_FATAL
    if (0) {
#else
    if (hd_cmp_ne((uint64_t)block_id, (uint64_t)HD_DUMMY_ID) & hd_cmp_eq((uint64_t)found_real, 0)) {   /* H3D branch-free */
#endif
        char _buf[384];
        snprintf(_buf, sizeof(_buf),
            "[FATAL] coram_missing_block site=access bid=%u op=%c old_leaf=%u new_leaf=%u result_id=%u stash=%u/%u N=%u D=%u Z=%u bs=%u data=%u node_pt=%u node_ct=%u tid=%u evict=%u",
            block_id, op, old_leaf, new_leaf,
            coram_get_id(st->result_block),
            hd_coram_stash_count(st), st->stash_cap,
            st->N, st->D, st->Z, st->block_stride, st->data_size,
            st->node_pt_size, st->node_ct_size, (unsigned)st->tree_id,
            st->evict_counter);
        HD_FATAL_MSG(_buf);
    }

    /* 5. read or write */
    uint8_t *data_ptr = coram_get_data(st->result_block);
    uint64_t flag_w = hd_cmp_eq((uint64_t)op, (uint64_t)'w');
    uint64_t flag_r = hd_cmp_eq((uint64_t)op, (uint64_t)'r');
    if (data_in != NULL)
        hd_cmov_buf(flag_w, data_ptr, data_in, st->data_size);
    if (data_out != NULL)
        hd_cmov_buf(flag_r, data_out, data_ptr, st->data_size);

    /* 6. upload path (target block removed) */
    upload_path(st, old_leaf);

    /* 7. reinsert block with new leaf into stash */
    coram_set_leaf(st->result_block, new_leaf);
    coram_set_id(st->result_block, block_id);
#ifndef ABL_NO_SCANS
    uint32_t written = stash_insert(st, st->result_block);
#else
    uint32_t written = 1;
#endif
#ifdef ABL_NO_FATAL
    if (0) {
#else
    if (hd_cmp_ne((uint64_t)block_id, (uint64_t)HD_DUMMY_ID) & hd_cmp_eq((uint64_t)written, 0)) {
#endif
        char _buf[256];
        snprintf(_buf, sizeof(_buf),
            "[FATAL] coram_stash_overflow site=access bid=%u op=%c old_leaf=%u new_leaf=%u stash=%u/%u N=%u D=%u Z=%u tid=%u evict=%u",
            block_id, op, old_leaf, new_leaf,
            hd_coram_stash_count(st), st->stash_cap,
            st->N, st->D, st->Z, (unsigned)st->tree_id,
            st->evict_counter);
        HD_FATAL_MSG(_buf);
    }

    /* 8. deterministic eviction (two paths) */
#ifndef ABL_NO_EVICT
#ifdef STASH_HIST
    { uint32_t c = hd_coram_stash_count(st); st->hist_pre[c > 64 ? 64 : c]++; }
#endif
    eviction_routine(st);
#ifdef STASH_HIST
    { uint32_t c = hd_coram_stash_count(st); st->hist_post[c > 64 ? 64 : c]++; }
#endif
#endif
}

uint32_t hd_coram_stash_count(const HdCoramState *st) {
    /* diagnostic only, not constant-time */
    uint32_t count = 0;
    for (uint32_t k = 0; k < st->stash_cap; k++) {
        const uint8_t *slot = st->stash + k * st->block_stride;
        if (coram_get_id(slot) != HD_DUMMY_ID)
            count++;
    }
    return count;
}

#ifdef BENCH_EXPOSE
void bench_posmap_scan(HdCoramState *st, uint32_t block_id,
                       uint32_t new_leaf, uint32_t *old_leaf) {
    posmap_scan(st, block_id, new_leaf, old_leaf);
}
#endif

#ifdef FIX_BATCH
/* One public pass over the map, with all request vectors touched at each
 * entry. Repeated IDs receive a sequential old->new label chain. All map
 * writes use the last new label for that ID, so SIMD OR reduction is exact.
 * A shard has one owner throughout label planning and ordered accesses. */
void hd_coram_batch_labels(HdCoramState *st, const uint32_t *ids, uint32_t n,
                            uint32_t *old_leaves,uint32_t *new_leaves) {
    enum { PAD=216 };
    if(n>213) HD_FATAL("batch_size");
    uint32_t bid[PAD] __attribute__((aligned(32)));
    uint32_t last[PAD] __attribute__((aligned(32)));
    uint32_t old[PAD] __attribute__((aligned(32)));
    uint32_t fresh[PAD] __attribute__((aligned(32)));
    if(sgx_read_rand((uint8_t*)fresh,sizeof(fresh))!=SGX_SUCCESS) HD_FATAL("batch_leaf_rng");
    for(uint32_t i=0;i<PAD;++i) {bid[i]=i<n?ids[i]:UINT32_MAX;fresh[i]&=st->N-1;last[i]=fresh[i];old[i]=0;}
    for(uint32_t i=0;i<n;++i) for(uint32_t j=i+1;j<n;++j)
        hd_cmov_u32(hd_cmp_eq(bid[i],bid[j]), &last[i], fresh[j]);
    uint32_t vectors=(n+7)/8;
    for(uint32_t i=0;i<st->posmap_n;++i) {
        uint32_t cur=st->posmap[i];
        __m256i ix=_mm256_set1_epi32(i), val=_mm256_set1_epi32(cur);
        __m256i selected=_mm256_setzero_si256(), any=_mm256_setzero_si256();
        for(uint32_t k=0;k<vectors;++k) {
            __m256i match=_mm256_cmpeq_epi32(ix,_mm256_load_si256((const __m256i*)(bid+8*k)));
            __m256i ov=_mm256_load_si256((const __m256i*)(old+8*k));
            _mm256_store_si256((__m256i*)(old+8*k),_mm256_blendv_epi8(ov,val,match));
            selected=_mm256_or_si256(selected,_mm256_and_si256(match,_mm256_load_si256((const __m256i*)(last+8*k))));
            any=_mm256_or_si256(any,match);
        }
        __m128i sv=_mm_or_si128(_mm256_castsi256_si128(selected),_mm256_extracti128_si256(selected,1));
        __m128i av=_mm_or_si128(_mm256_castsi256_si128(any),_mm256_extracti128_si256(any,1));
        sv=_mm_or_si128(sv,_mm_srli_si128(sv,8));sv=_mm_or_si128(sv,_mm_srli_si128(sv,4));
        av=_mm_or_si128(av,_mm_srli_si128(av,8));av=_mm_or_si128(av,_mm_srli_si128(av,4));
        uint32_t mask=(uint32_t)_mm_cvtsi128_si32(av),nv=(uint32_t)_mm_cvtsi128_si32(sv);
        st->posmap[i]=(cur & ~mask) | nv;
    }
    for(uint32_t i=0;i<n;++i) {
        for(uint32_t j=0;j<i;++j) hd_cmov_u32(hd_cmp_eq(bid[i],bid[j]),&old[i],fresh[j]);
        old_leaves[i]=old[i];new_leaves[i]=fresh[i];
    }
}
#endif

#ifdef H3B
/* Setup-time placement, as hd_coram_bulk_load_block but the leaf is returned to the caller, who stores it in the
 * next map level. Not oblivious; runs before any query. */
uint32_t hd_coram_bulk_place(HdCoramState *st, uint32_t block_id, const uint8_t *data) {
    uint32_t leaf = hd_rand_u32_checked("coram_bulk_place_leaf") & (st->N - 1);
    uint8_t *bucket_pt = st->path_buf;
    for (int level = (int)st->D; level >= 0; level--) {
        uint32_t ni = coram_path_node(leaf, st->D, (uint32_t)level);
        read_node(st, ni, bucket_pt);
        for (uint32_t z = 0; z < st->Z; z++) {
            uint8_t *blk = bucket_pt + z * st->block_stride;
            if (coram_get_id(blk) == HD_DUMMY_ID) {
                coram_set_id(blk, block_id);
                coram_set_leaf(blk, leaf);
                memcpy(coram_get_data(blk), data, st->data_size);
                write_node(st, ni, bucket_pt);
                return leaf;
            }
        }
    }
    uint8_t *tmp = st->hold_block;
    coram_set_id(tmp, block_id);
    coram_set_leaf(tmp, leaf);
    memcpy(coram_get_data(tmp), data, st->data_size);
    if (stash_insert(st, tmp) == 0) HD_FATAL("coram_bulk_place_stash_overflow");
    return leaf;
}

/* As hd_coram_access_labels, with step 5 replaced by fn on the block's payload. fn runs on every access and must
 * itself be oblivious; the block must exist. */
void hd_coram_access_fn(HdCoramState *st, uint32_t block_id, uint32_t old_leaf, uint32_t new_leaf,
                         void (*fn)(uint8_t *data, void *ctx), void *ctx) {
    uint32_t D = st->D, bs = st->block_stride;
    fetch_path(st, old_leaf);
    memset(st->result_block, 0, bs);
    coram_set_id(st->result_block, HD_DUMMY_ID);
    uint32_t found_real = 0;
    for (uint32_t d = 0; d <= D; d++) {
        for (uint32_t k = 0; k < st->Z; k++) {
            uint8_t *blk = path_block(st, d, k);
            uint32_t b_id = coram_get_id(blk);
            uint64_t match = hd_cmp_eq((uint64_t)b_id, (uint64_t)block_id);
            hd_cmov_buf(match, st->result_block, blk, bs);
            hd_cmov_u32(match, &found_real, 1);
            cmov_field_u32(match, blk + CORAM_ID_OFF, HD_DUMMY_ID);
        }
    }
    for (uint32_t k = 0; k < st->stash_cap; k++) {
        uint8_t *blk = st->stash + k * bs;
        uint32_t b_id = coram_get_id(blk);
        uint64_t match = hd_cmp_eq((uint64_t)b_id, (uint64_t)block_id) & hd_cmp_ne((uint64_t)b_id, (uint64_t)HD_DUMMY_ID);
        hd_cmov_buf(match, st->result_block, blk, bs);
        hd_cmov_u32(match, &found_real, 1);
        cmov_field_u32(match, blk + CORAM_ID_OFF, HD_DUMMY_ID);
    }
    if (found_real == 0) HD_FATAL("coram_access_fn_missing_block");
    fn(coram_get_data(st->result_block), ctx);
    upload_path(st, old_leaf);
    coram_set_leaf(st->result_block, new_leaf);
    coram_set_id(st->result_block, block_id);
    if (stash_insert(st, st->result_block) == 0) HD_FATAL("coram_access_fn_stash_overflow");
#ifdef STASH_HIST
    { uint32_t c = hd_coram_stash_count(st); st->hist_pre[c > 64 ? 64 : c]++; }
#endif
    eviction_routine(st);
#ifdef STASH_HIST
    { uint32_t c = hd_coram_stash_count(st); st->hist_post[c > 64 ? 64 : c]++; }
#endif
}
#endif
