/*
 * hd_types.h — Core data structures for Index ORAM, stash, and BucketMap.
 */
#ifndef HD_TYPES_H
#define HD_TYPES_H

#include <stdint.h>
#include "sgx_tcrypto.h"
#include "sgx_thread.h"
#include "hd_params.h"

/* Index ORAM block, packed.
 * 13B metadata + HD_C dataset-sized entries.
 * Used in tree nodes (Z=3 per node) and stash slots. */
typedef struct __attribute__((packed)) {
    uint8_t  valid;                              /* 1 = real, 0 = dummy       */
    uint32_t block_id;
    uint32_t range_id;
    uint16_t chunk_index;                        /* offset within range       */
    uint16_t n_valid;                            /* valid entries in chunk    */
    struct __attribute__((packed)) {
        uint32_t vec_id;
        uint8_t  pq_code[HD_PQ_CODE_BYTES];    /* packed 4-bit codes        */
    } entries[HD_C];
} HdIndexBlock;

/* Plaintext node: Z contiguous blocks, no encryption overhead.
 * Encrypted nodes in host DRAM add HD_AUTH_OVERHEAD on top. */
#define HD_INDEX_NODE_PT_SIZE  (HD_Z_INDEX * HD_INDEX_BLOCK_SIZE)

/* Stash storage — paired metadata + payload pools (C2).
 *
 * Stash storage is split into two parallel arrays per sub-tree, each
 * indexed by the same slot index i in [0, stash_capacity):
 *   - HdStashMeta replicates the HdIndexBlock 13 B header into a
 *     20 B naturally-aligned struct, so metadata-only scans
 *     (BatchEvict Pass 1, read_range, stash_count, stash_block_ids,
 *     extract_candidates filter pass) hit a dense cache-friendly
 *     array. Per-slot stride drops from 488 B to 20 B (24x cache
 *     traffic reduction on these paths).
 *   - HdStashPayload aliases HdIndexBlock so BatchEvict Pass 2's
 *     contiguous hd_cmov_buf into node_pt[z] needs no layout-
 *     conversion step.
 *
 * Pool layout: pipe_stash_pool is split into pipe_stash_meta_pool +
 * pipe_stash_payload_pool, advanced lockstep by one offset counter.
 *
 * Mirror-write contract. Header fields replicated on both sides
 * (valid, block_id, range_id, chunk_index, n_valid) are written at
 * three sites:
 *   - stash_insert        — paired CMOV-buf under the same flag
 *   - hd_roram_init      — paired memset of both pools at init
 *   - populate_subtree_blocks — setup-time mirror of n_valid after
 *                               POPULATE_BLK rewrites the payload.
 * Query-time writes remain CMOV-gated under public loop bounds. */
typedef struct {
    uint32_t block_id;        /* mirrors HdIndexBlock.block_id     */
    uint32_t range_id;        /* mirrors HdIndexBlock.range_id     */
    uint32_t leaf_label;      /* primary copy                        */
    uint16_t chunk_index;     /* mirrors HdIndexBlock.chunk_index   */
    uint16_t n_valid;         /* mirrors HdIndexBlock.n_valid       */
    uint8_t  valid;           /* mirrors HdIndexBlock.valid         */
    uint8_t  occupied;        /* primary copy                        */
    uint8_t  _pad[2];         /* pad to alignof(uint32_t) = 4        */
} HdStashMeta;

typedef HdIndexBlock HdStashPayload;

static_assert(sizeof(HdStashMeta)    == 20,  "HdStashMeta must be 20 B");
static_assert(sizeof(HdStashPayload) == HD_INDEX_BLOCK_SIZE,
              "HdStashPayload must match HD_INDEX_BLOCK_SIZE");

/* rORAM sub-tree state. One instance per sub-tree.
 * All storage is caller-allocated; this struct holds pointers and geometry. */
typedef struct {
    /* tree geometry */
    uint32_t n_leaves;          /* N = 2^h */
    uint32_t height;
    uint32_t range_size;        /* 2^s blocks per range */
    uint32_t n_ranges;

    /* caller-allocated storage */
    uint8_t       *tree;        /* (2N-1) x HD_INDEX_NODE_SIZE bytes, AES-GCM-128 ciphertext */
    /* Per-sub-tree Merkle integrity layer mirroring the BFS tree shape.
     * (2N-1) x 32 bytes of SHA-256 in host DRAM, indexed identically to
     * `tree`: a CORAM-leaf entry (level == height) is SHA-256 of the
     * node's [IV|ct|tag] (HD_INDEX_NODE_SIZE bytes); an internal entry
     * is SHA-256 of the concatenation of the node's own ciphertext and
     * its two children's Merkle entries.  The hashes are not secret.
     * merkle_root is the in-EPC 32-byte anchor that every sub-forest
     * verify must recompute up to; it is updated in place after each
     * fetch_nodes_to_stash and after BatchEvict Phase 2.  Closes the
     * same-position rollback gap that AES-GCM AAD alone does not catch
     * (AAD already binds (st_id, level, bucket_idx), so cross-position
     * swaps were already covered).  Every node -- leaf and internal --
     * is bound, so an internal-bucket rollback is also detected.        */
    uint8_t       *merkle;      /* (2N-1) x 32 bytes (host DRAM) */
    uint8_t        merkle_root[32];

    HdStashMeta    *stash_meta;
    HdStashPayload *stash_payload;
    uint32_t      *posmap;      /* n_ranges entries: leaf_start per range */

    uint32_t stash_capacity;
    uint32_t stash_occ_cur;   /* current stash occupancy; incremental counter,
                                  must equal popcount(stash_meta[i].occupied)
                                  at every public synchronization point */
    uint32_t stash_hwm;       /* max value of stash_tail ever observed for
                                  this sub-tree; monotone non-decreasing.
                                  Retained for telemetry compatibility. */
    uint32_t stash_tail;      /* next-free-slot index. Monotone non-decreasing
                                  between compactions; reset to stash_occ_cur
                                  at compaction. Query-time scans use public
                                  stash_capacity bounds. */
    uint32_t compact_seq;     /* Counter, +=1 per compaction event. Public.
                                  Diagnostic only. */
    uint32_t evict_counter;     /* next eviction start leaf */

    /* Eviction-rate amortisation. evict_rate is the public per-sub-tree
     * firing-rate parameter A (>= 1): BatchEvict runs only when
     * evict_probe_count is a multiple of evict_rate. Both fields are
     * public — evict_rate is a setup parameter and evict_probe_count
     * runs over public slot indices (per-sub-tree slot count is public
     * in VH mode and exposed via the storage channel in fast mode).
     * evict_probe_count is reset to 0 for every sub-tree at per-query
     * handler entry; evict_counter (the bit-reversed eviction-start
     * schedule) persists across queries. */
    uint32_t evict_rate;
    uint32_t evict_probe_count;

    /* Per-sub-tree AES-GCM-128 key.  Generated in hd_roram_init via
     * sgx_read_rand.  Bound to (st_id, level, bucket_idx) AAD on every
     * node encrypt/decrypt. */
#ifdef FIX_IV
    uint64_t *versions; /* Trusted, zeroed when a fresh key is generated. */
#endif
    sgx_aes_gcm_128bit_key_t key;

    /* Cached IPP AES-GCM context for the sub-tree's lifetime.
     * ippsAES_GCMInit runs once per sub-tree at hd_roram_init
     * with a FATAL guard if ippsAES_GCMGetSize returns a value
     * larger than HD_IPP_GCM_STATE_CAP.  16-byte alignment is
     * required for the AES round keys embedded in the IPP state
     * on x86-64 with AES-NI. */
    uint8_t ipp_state[HD_IPP_GCM_STATE_CAP] __attribute__((aligned(16)));

    /* Sub-tree identifier.  Caller-set between hd_roram_init and
     * hd_roram_fill_dummy.  Leading 2 bytes of AAD per hd_build_aad. */
    uint16_t st_id;

} HdSubTreeState;

/* BucketMap entry — maps an LSH bucket to its sub-tree and range.
 * One per non-empty bucket. Packed to 17 bytes to keep the CMOV
 * scan footprint small (51,200 entries x 17 B = 870,400 B for GloVe). */
typedef struct __attribute__((packed)) {
    uint32_t bucket_id;       /* LSH hash bucket identifier */
    uint8_t  size_class;      /* s value (0..14; 15 sentinel) */
    uint32_t subtree_id;
    uint32_t range_id;        /* range index within sub-tree */
    uint32_t leaf_label;      /* current posmap leaf (read/written during access) */
} HdBucketMapEntry;
/* Total: 4 + 1 + 4 + 4 + 4 = 17 bytes packed */

/* compile-time size checks */
static_assert(sizeof(HdIndexBlock) == HD_INDEX_BLOCK_SIZE,
              "HdIndexBlock must be exactly HD_INDEX_BLOCK_SIZE bytes");

static_assert(sizeof(HdBucketMapEntry) == 17,
              "HdBucketMapEntry must be exactly 17 bytes packed");

/* Split-tree descent node.
 * One node = one descent step. Leaves are fixpoints (child0_node ==
 * child1_node == this node's own index) so the fixed-depth resolver
 * walk stays put once it reaches one. plane_idx is always an in-bounds
 * index into split_planes; the dot product is computed unconditionally
 * and CMOV-gated by the children, never by branching.
 *
 * The trivial node (split_nodes[0]) is a leaf with leaf_bid set to the
 * sentinel HD_MAX_BUCKETS. The resolver detects the sentinel and
 * CMOV-substitutes primary_bid as the resolved leaf bid; this lets all
 * un-split and empty primaries share one node, keeping n_split_nodes
 * bounded by (1 trivial + n_internal + n_real_split_leaves). */
typedef struct __attribute__((packed)) {
    uint16_t plane_idx;
    uint16_t is_leaf;       /* debug/audit; never used for control flow */
    uint32_t leaf_bid;      /* real leaves: sub-bucket id; trivial: sentinel */
    uint32_t child0_node;
    uint32_t child1_node;
} HdSplitNode;

static_assert(sizeof(HdSplitNode) == 16,
              "HdSplitNode must be exactly 16 bytes packed");

/* Candidate entry — vec_id + PQ code, extracted during Phase 1.
 * Defined here instead of hd_pipeline.h to avoid circular includes. */
typedef struct __attribute__((packed)) {
    uint32_t vec_id;
    uint8_t  pq_code[HD_PQ_CODE_BYTES];
} HdCandidate;

static_assert(sizeof(HdCandidate) == HD_INDEX_ENTRY_SIZE,
              "HdCandidate must match HD_INDEX_ENTRY_SIZE");

#endif /* HD_TYPES_H */
