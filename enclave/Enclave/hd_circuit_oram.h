/*
 * hd_circuit_oram.h — Circuit ORAM (Data ORAM) for full vector retrieval.
 * Based on ZeroTrace (Wang et al., CCS 2015), rewritten with flat-array
 * stash, Huddle CMOV primitives, and AES-GCM-128 encryption.
 * 0-indexed BFS tree layout, no STL or dynamic allocation.
 */

#ifndef HD_CIRCUIT_ORAM_H
#define HD_CIRCUIT_ORAM_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "sgx_tcrypto.h"
#include "ipp/ippcp.h"
#include "hd_params.h"

/* Serialized block layout:
 *   [block_id (4B)] [leaf_label (4B)] [data (data_size B)]
 * block_id == HD_DUMMY_ID means dummy. */
#define CORAM_ID_OFF    0
#define CORAM_LEAF_OFF  4
#define CORAM_DATA_OFF  8
#define CORAM_META_SIZE 8

/* Data-ORAM payload layout.  HD_TEXT_PAD is the text-byte capacity;
 * the uint32 length header immediately precedes those bytes. */
#define HD_DATA_VEC_ID_OFFSET       0u
#define HD_DATA_TEXT_LEN_OFFSET     (HD_DATA_EMBED_OFFSET + HD_EMBEDDING_DIM * sizeof(float))
#define HD_DATA_TEXT_BYTES_OFFSET   (HD_DATA_TEXT_LEN_OFFSET + 4u)
#define HD_DATA_TEXT_SLOT_SIZE      (4u + HD_TEXT_PAD)

#if HD_TEXT_PAD > 0
#define HD_DATA_TEXT_FIELD uint8_t text[HD_TEXT_PAD];
#else
#define HD_DATA_TEXT_FIELD
#endif

typedef struct __attribute__((packed)) {
    uint32_t vec_id;
    float    embedding[HD_EMBEDDING_DIM];
    uint32_t text_len;
    HD_DATA_TEXT_FIELD
    uint8_t  valid;
} HdDataBlock;

#undef HD_DATA_TEXT_FIELD

static_assert(sizeof(HdDataBlock) == HD_DATA_BLOCK_SIZE,
              "HdDataBlock must be exactly HD_DATA_BLOCK_SIZE bytes");
static_assert(offsetof(HdDataBlock, vec_id) == HD_DATA_VEC_ID_OFFSET,
              "HdDataBlock vec_id offset mismatch");
static_assert(offsetof(HdDataBlock, embedding) == HD_DATA_EMBED_OFFSET,
              "HdDataBlock embedding offset mismatch");
static_assert(offsetof(HdDataBlock, text_len) == HD_DATA_TEXT_LEN_OFFSET,
              "HdDataBlock text_len offset mismatch");
#if HD_TEXT_PAD > 0
static_assert(offsetof(HdDataBlock, text) == HD_DATA_TEXT_BYTES_OFFSET,
              "HdDataBlock text offset mismatch");
#endif
static_assert(offsetof(HdDataBlock, valid) == HD_DATA_VALID_OFFSET,
              "HdDataBlock valid offset mismatch");

/* Encrypted node on host DRAM:
 *   [IV (12B)] [ciphertext: Z * block_stride B] [TAG (16B)]
 * AAD = {tree_id (2B), node_index (4B)} */

typedef struct {
    /* tree geometry */
    uint32_t N;              /* logical blocks = number of leaves */
    uint32_t D;              /* height: N = 2^D */
    uint32_t Z;              /* blocks per bucket */
    uint32_t data_size;      /* payload bytes per block */
    uint32_t block_stride;   /* CORAM_META_SIZE + data_size */
    uint32_t node_pt_size;   /* Z * block_stride (plaintext) */
    uint32_t node_ct_size;   /* node_pt_size + HD_AUTH_OVERHEAD */

    /* stash: flat array of serialized blocks.
     * Empty slot = block_id is HD_DUMMY_ID. */
    uint8_t  *stash;
    uint32_t  stash_cap;

    /* position map: posmap[block_id] = leaf_label (0-based).
     * posmap_n is the number of entries the oblivious posmap scan walks.
     * Default (single-ORAM): set by hd_coram_init to N.  Sharded use
     * (one shared posmap across W shards, block_id in the global vid
     * range): caller overrides posmap_n to the global ceiling after
     * hd_coram_init so the scan covers the full vid domain. */
    uint32_t *posmap;
    uint32_t  posmap_n;

    /* host DRAM tree: (2N-1) encrypted nodes, 0-indexed BFS */
    uint8_t  *tree_storage;

    /* Per-shard Merkle integrity layer mirroring the BFS tree shape.
     * merkle_storage holds (2N-1) 32-byte hashes in host DRAM,
     * indexed identically to tree_storage: a CORAM-leaf entry
     * (i in [N-1, 2N-2]) is SHA-256 of the full node ciphertext
     * [IV|ct|tag]; an internal entry (i in [0, N-2]) is SHA-256 of
     * the concatenation of its two children entries. The hashes are
     * not secret. merkle_root is the in-enclave 32-byte anchor that
     * every path read must recompute up to; it is updated in place
     * after each upload_path. Closes same-position rollback of a
     * previously-valid ciphertext that AES-GCM AAD alone does not
     * catch (AAD already binds tree_id and node_index, so the
     * cross-position swap case is already covered). */
    uint8_t  *merkle_storage;
    uint8_t   merkle_root[32];

    /* reverse-lexicographic eviction counter */
    uint32_t  evict_counter;
    /* tree ID for AAD (consistent with rORAM) */
    uint16_t  tree_id;

#ifdef FIX_IV
    uint64_t *versions; /* Trusted, zeroed when a fresh key is generated. */
#endif
    sgx_aes_gcm_128bit_key_t key;

    /* Cached IPP AES-GCM context for the Data-ORAM lifetime.
     * ippsAES_GCMInit runs once per Circuit-ORAM instance at
     * hd_coram_init with a FATAL guard if ippsAES_GCMGetSize
     * returns a value larger than HD_IPP_GCM_STATE_CAP.
     * 16-byte alignment is required for the AES round keys
     * embedded in the IPP state on x86-64 with AES-NI. */
    uint8_t ipp_state[HD_IPP_GCM_STATE_CAP] __attribute__((aligned(16)));

    /* scratch buffers (caller pre-allocates) */
    uint32_t *deepest;       /* D+2 entries */
    uint32_t *target;        /* D+2 entries */
    int32_t  *deepest_pos;   /* D+2 entries */
    int32_t  *target_pos;    /* D+2 entries */
    uint8_t  *path_buf;      /* (D+1) * Z * block_stride */
    uint8_t  *hold_block;    /* block_stride bytes */
    uint8_t  *write_block;   /* block_stride bytes */
    uint8_t  *result_block;  /* block_stride bytes */
    uint8_t  *node_enc_buf;  /* node_ct_size bytes */
#ifdef STASH_HIST
    uint32_t hist_pre[65], hist_post[65];
#endif
} HdCoramState;

/* --- Public API --- */

/* Initialize derived fields and generate encryption key.
 * Caller must set N, Z, data_size, stash_cap, tree_storage,
 * posmap, stash, and all scratch pointers before calling. */
void hd_coram_init(HdCoramState *st);

/* Encrypt every tree node as Z dummy blocks. Call once after init. */
void hd_coram_fill_dummy(HdCoramState *st);

/* Compute the per-shard Merkle tree over the current ciphertext state
 * of tree_storage and snapshot the root into st->merkle_root. Must be
 * called once after the last populating step (hd_coram_fill_dummy and
 * any subsequent hd_coram_bulk_load_block) and before the first
 * hd_coram_access. Subsequent hd_coram_access calls maintain
 * merkle_storage and merkle_root incrementally on each upload_path.
 *
 * Requires st->merkle_storage to point at (2N-1) * 32 bytes of host
 * DRAM, allocated by the caller alongside st->tree_storage. */
void hd_coram_merkle_build(HdCoramState *st);

/* Oblivious read/write.
 * op='r': reads block_id into data_out (data_in ignored).
 * op='w': writes data_in to block_id, old payload into data_out.
 * External trace is identical for all (block_id, op) combinations. */
void hd_coram_access(HdCoramState *st, uint32_t block_id, char op,
                      const uint8_t *data_in, uint8_t *data_out);

void hd_coram_access_labels(HdCoramState *st, uint32_t block_id, char op,
    const uint8_t *data_in, uint8_t *data_out,uint32_t old_leaf,uint32_t new_leaf);
#ifdef FIX_BATCH
void hd_coram_batch_labels(HdCoramState *st,const uint32_t *ids,uint32_t n,
                            uint32_t *old_leaves,uint32_t *new_leaves);
#endif

/* Bulk-load a single block into the tree at setup time.
 *
 * Pre-conditions:
 *   - hd_coram_init has been called.
 *   - hd_coram_fill_dummy has been called (every bucket holds Z dummies).
 *   - No hd_coram_access has been called yet on this state.
 *
 * Behaviour:
 *   - Picks a random leaf for block_id, writes it into st->posmap[block_id].
 *   - Walks the leaf path bottom-up. At each level: decrypts the bucket,
 *     scans for the first dummy slot, places the block if found,
 *     re-encrypts the bucket, returns. If no slot on the entire path,
 *     inserts into the stash.
 *
 * This is setup-time-only; branching is retained, control flow is public.
 * Bit-identical access patterns are not guaranteed against hd_coram_access.
 * The resulting tree state is functionally equivalent: every block_id is
 * retrievable via subsequent hd_coram_access calls, and the position map
 * is consistent with the bucket placement.
 *
 * Caller passes data_size bytes of payload. Block metadata (id, leaf)
 * is written by this function. */
void hd_coram_bulk_load_block(HdCoramState *st,
                               uint32_t block_id,
                               const uint8_t *data);

/* Count occupied stash slots. Test/debug only, not constant-time. */
uint32_t hd_coram_stash_count(const HdCoramState *st);

/* --- Inline accessors for serialized blocks --- */

static inline uint32_t coram_get_id(const uint8_t *blk) {
    uint32_t v;
    memcpy(&v, blk + CORAM_ID_OFF, 4);
    return v;
}

static inline uint32_t coram_get_leaf(const uint8_t *blk) {
    uint32_t v;
    memcpy(&v, blk + CORAM_LEAF_OFF, 4);
    return v;
}

static inline void coram_set_id(uint8_t *blk, uint32_t id) {
    memcpy(blk + CORAM_ID_OFF, &id, 4);
}

static inline void coram_set_leaf(uint8_t *blk, uint32_t leaf) {
    memcpy(blk + CORAM_LEAF_OFF, &leaf, 4);
}

static inline uint8_t *coram_get_data(uint8_t *blk) {
    return blk + CORAM_DATA_OFF;
}

static inline const uint8_t *coram_get_data_const(const uint8_t *blk) {
    return blk + CORAM_DATA_OFF;
}

static inline int coram_is_dummy(const uint8_t *blk) {
    return coram_get_id(blk) == 0xFFFFFFFF;
}

/* --- Tree geometry helpers --- */

/* Node index in 0-indexed BFS for bucket at `level` on path to `leaf`. */
static inline uint32_t coram_path_node(uint32_t leaf, uint32_t D,
                                       uint32_t level) {
    uint32_t N = 1u << D;
    return ((N + leaf) >> (D - level)) - 1;
}

#ifdef H3B
uint32_t hd_coram_bulk_place(HdCoramState *st, uint32_t block_id, const uint8_t *data);
void hd_coram_access_fn(HdCoramState *st, uint32_t block_id, uint32_t old_leaf, uint32_t new_leaf,
                         void (*fn)(uint8_t *data, void *ctx), void *ctx);
#endif
#endif /* HD_CIRCUIT_ORAM_H */
