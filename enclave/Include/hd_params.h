/*
 * hd_params.h - All system parameters for Huddle.
 * Every constant is set based on experiment results or design decisions.
 * Don't hardcode these values elsewhere - always use these defines.
 */
#ifndef HD_PARAMS_H
#define HD_PARAMS_H

#define HD_DATASET_GLOVE100  1
#define HD_DATASET_SIFT128   2

#ifndef HD_DATASET
#define HD_DATASET HD_DATASET_GLOVE100
#endif

/* LSH parameters */
#ifndef HD_K
#define HD_K               11
#endif
#ifndef HD_L
#define HD_L               25
#endif
#ifndef HD_ELL
#define HD_ELL             10
#endif
#define HD_TOTAL_PROBES    (HD_L * HD_ELL)

/* chunking: how many vectors per ORAM block */
#define HD_C               16

/* Dataset-dependent vector, PQ, and block layout. */
#if HD_DATASET == HD_DATASET_GLOVE100
#define HD_PQ_M              35
#define HD_PQ_KSUB           16
#define HD_PQ_DSUB           3
#define HD_PQ_CODE_BYTES     18
#define HD_INDEX_ENTRY_SIZE  22
#define HD_EMBEDDING_DIM     100
#define HD_TEXT_PAD          512
#define HD_DATA_BLOCK_SIZE   921
/* HD_N_VECTORS is the operating-point corpus size for this dataset.
 * Overridable by -DHD_N_VECTORS=<value> for N-scale sweeps; the dataset
 * default applies only when no override is given. */
#ifndef HD_N_VECTORS
#define HD_N_VECTORS         308000
#endif
#elif HD_DATASET == HD_DATASET_SIFT128
#define HD_PQ_M              64
#define HD_PQ_KSUB           16
#define HD_PQ_DSUB           2
#define HD_PQ_CODE_BYTES     32
#define HD_INDEX_ENTRY_SIZE  36
#define HD_EMBEDDING_DIM     128
#define HD_TEXT_PAD          0
#define HD_DATA_BLOCK_SIZE   521
#ifndef HD_N_VECTORS
#define HD_N_VECTORS         1000000
#endif
#else
#error "Unknown HD_DATASET"
#endif

/* HD_VECTOR_DIM is the working dim of queries / LSH planes / PQ centroids.
 * For PQ layouts where HD_PQ_M does not divide HD_EMBEDDING_DIM (e.g. M=35
 * over GloVe d=100), the host pads vectors with constant zeros to
 * HD_PQ_M * HD_PQ_DSUB; the pad contributes nothing to any dot product or
 * L2 and is ranking-preserving. HD_EMBEDDING_DIM still governs the Data ORAM
 * embedding block. */
#define HD_VECTOR_DIM        (HD_PQ_M * HD_PQ_DSUB)
#define HD_DATA_EMBED_OFFSET 4u
#define HD_DATA_VALID_OFFSET (HD_DATA_BLOCK_SIZE - 1u)

/* Index ORAM - rORAM sub-trees */
#define HD_Z_INDEX         3       /* blocks per bucket */
#define HD_H_CAP           15      /* max tree height */
#define HD_NUM_SIZE_CLASSES 16     /* size classes s=0..15 */

/* Eviction-rate amortisation: BatchEvict fires once every HD_EVICT_RATE
 * dispatched probes per sub-tree. Batch size (2*range_size) and the
 * bit-reversed evict_counter schedule are unchanged; only the firing
 * frequency is reduced. Setting HD_EVICT_RATE=1 reproduces per-probe
 * eviction. The rate is exposed as a per-sub-tree field on
 * HdSubTreeState so per-sub-tree rates can be loaded from config
 * later; for now every sub-tree takes this global value at init. */
#ifndef HD_EVICT_RATE
#define HD_EVICT_RATE      1u
#endif
#if HD_EVICT_RATE < 1u
#error "HD_EVICT_RATE must be at least 1."
#endif

/* Background eviction: bound the per-sub-tree stash under a long query
 * stream. After each query's Phase 1 exit drain the dispatcher evicts the
 * sub-trees due on this query, as no-probe BatchEvict jobs on a fixed
 * public schedule, so sub-trees that are lightly or never probed within a
 * window still drain rather than growing without bound. The probe-driven
 * HD_EVICT_RATE gate above only covers sub-trees probed that query.
 *
 * HD_BG_EVICT_BATCH = 0 disables the sweep (the pre-change baseline).
 * Any value > 0 enables it; the set swept each query is then determined by
 * the size-class-weighted schedule HD_BG_EVICT_K below, not by this value.
 * HD_BG_EVICT_ROUNDS is the eviction depth per visited sub-tree: each
 * visit runs BatchEvict that many times, advancing evict_counter one
 * bit-reversed eviction path per round. All are public compile-time
 * constants; the swept set is a function of the public schedule step and
 * the public per-sub-tree size class only, never of any secret. */
#ifndef HD_BG_EVICT_BATCH
#define HD_BG_EVICT_BATCH  512u   /* shipped default: uniform sweep on (gate; the */
                                   /* swept set is set by HD_BG_EVICT_K=1 below).  */
#endif
#ifndef HD_BG_EVICT_ROUNDS
#define HD_BG_EVICT_ROUNDS 1u
#endif
#if HD_BG_EVICT_ROUNDS < 1u
#error "HD_BG_EVICT_ROUNDS must be at least 1."
#endif

/* Size-class weighting of the background sweep. A sub-tree's eviction
 * period is P[sc] = max(1, HD_BG_EVICT_K >> sc), where sc = log2(range_size)
 * is the public size class. Large classes (high sc, high steady-state
 * stash) are swept every query; small classes (low sc, slow fill) once
 * every K>>sc queries. Sub-tree st is swept on schedule step q iff
 * (q + st) % P[sc] == 0, which spreads a class's sub-trees evenly across
 * its period so per-query eviction work stays smooth. K = 1 reduces to the
 * uniform sweep (every sub-tree every query). The swept set is a function
 * of the public schedule step and the public size class only, never of any
 * secret. Tuned for peak (hence cap, hence scan cost) minimisation. */
#ifndef HD_BG_EVICT_K
#define HD_BG_EVICT_K      1u
#endif
#if HD_BG_EVICT_K < 1u
#error "HD_BG_EVICT_K must be at least 1."
#endif

/* Maximum populated size class at the largest planned test scale.
 * At size class s the range_size is 2^s blocks. The two bkts[] buffers
 * in Enclave/hd_roram.cpp (fetch_nodes_to_stash, hd_roram_batch_evict)
 * are written via compute_rng_buckets with up to rsz = 2 * range_size
 * entries, so they must be at least HD_MAX_RNG_BUCKETS long.
 *
 * N=100K legacy:
 *   HD_MAX_SIZE_CLASS = 8
 *   HD_MAX_RNG_BUCKETS = 512
 *
 * N=308K/1M post size-class bump:
 *   HD_MAX_SIZE_CLASS = 14. This covers SIFT/GloVe heavy buckets after
 *   the size-class bump and leaves class 15 as the sentinel upper guard.
 *   HD_MAX_RNG_BUCKETS = 2 * 2^14 = 32768. Each per-worker bkts[]
 *   stack array is therefore 32768 * 4 B = 128 KiB. */
#define HD_MAX_SIZE_CLASS    14u
#define HD_MAX_RNG_BUCKETS   (2u * (1u << HD_MAX_SIZE_CLASS))  /* = 32768 */

#if (HD_MAX_SIZE_CLASS >= HD_NUM_SIZE_CLASSES)
#error "HD_MAX_SIZE_CLASS must be strictly less than HD_NUM_SIZE_CLASSES (valid class index)."
#endif

/* Data ORAM - Circuit ORAM for full vector retrieval */
#define HD_Z_DATA          4       /* blocks per bucket */
#define HD_KPRIME          500     /* shortlist size sent to Phase 3 */
#define HD_KOUT            10      /* final top-k returned to host */

/* Service-equivalence build: return fixed-size 921-byte Data ORAM records
 * with the top-10 IDs. Off in the evaluated build. */
#ifndef HD_RETURN_PAYLOAD
#define HD_RETURN_PAYLOAD 0
#endif

/* Phase 3 data-ORAM shard count.  The Stage 2 sharded data ORAM holds
 * HD_PHASE3_SHARDS independent Circuit ORAMs; vec_ids partition across
 * them under a keyed PRF (see Enclave/hd_loadbal.h).  Default 7 keeps
 * Snoopy-style per-shard occupancy headroom for the K'=500 shortlist
 * at the production point. */
#define HD_PHASE3_SHARDS   7u

/* Per-shard routing batch size for the load balancer's outgoing
 * partition.  Sized from the Snoopy balls-into-bins bound for K'=500
 * and W=7 at 128-bit security: with B=213, the probability that any
 * shard receives more than B real shortlist entries is bounded by
 * ~2^-128.  W*B = 1491; next_pow2(W*B) = 2048.  Phase 3 issues exactly
 * B Circuit-ORAM accesses per shard regardless of the query. */
#define HD_PHASE3_B        213u

/* Per-shard Circuit-ORAM leaf count.  Power-of-two sized to the actual
 * dataset, not to HD_MAX_DATA_N (which is the position-map ceiling for
 * a single ORAM, not the capacity the shards must collectively provide).
 * The W shards hold the real dataset (GloVe N approx 308K, about 44K
 * vectors per shard at W=7); 65536 leaves leaves about 1.5x headroom
 * over the average per-shard occupancy.  The hard guarantee against
 * shard overflow is the runtime per-shard-overcapacity FATAL in
 * hd_coram_shards_build. */
#ifndef HD_DATA_SHARD_D
#define HD_DATA_SHARD_D    16u
#endif
#define HD_DATA_SHARD_N    (1u << HD_DATA_SHARD_D)
#if (HD_DATA_SHARD_N * HD_PHASE3_SHARDS) < HD_N_VECTORS
#error "Shard capacity (HD_DATA_SHARD_N * HD_PHASE3_SHARDS) < HD_N_VECTORS: raise HD_DATA_SHARD_D"
#endif

/* block sizes (bytes) */
#define HD_INDEX_META_SIZE   13    /* valid(1) + blk_id(4) + rng_id(4) + chunk_idx(2) + n_valid(2) */
#define HD_INDEX_BLOCK_SIZE  (HD_C * HD_INDEX_ENTRY_SIZE + HD_INDEX_META_SIZE)

/* AES-GCM-128 encryption overhead */
#define HD_IV_SIZE           12
#define HD_TAG_SIZE          16
#define HD_AUTH_OVERHEAD     (HD_IV_SIZE + HD_TAG_SIZE)  /* 28 bytes per node */
#define HD_AAD_SIZE          7     /* rORAM: sub_tree_id(2) + level(1) + node_index(4) */

/* encrypted node sizes: Z blocks + auth overhead */
#define HD_INDEX_NODE_SIZE   (HD_Z_INDEX * HD_INDEX_BLOCK_SIZE + HD_AUTH_OVERHEAD)

/* IPP AES-GCM state cap for per-sub-tree context caching.
 * Actual size queried from ippsAES_GCMGetSize at hd_roram_init with
 * a FATAL guard if the returned size exceeds this value. SGX SDK 2.25
 * returns 815 bytes on this build (measured); 2048 leaves a 2.5x margin
 * for future SDK updates. Full HD_MAX_SUBTREES cost: 256 * 2048 = 512 KiB total,
 * still well within EPC headroom. Raise and rebuild if the guard ever
 * fires on a future SDK. */
#define HD_IPP_GCM_STATE_CAP 2048u

/* stash */
#define HD_DUMMY_ID          0xFFFFFFFF

/* EPC budget - usable enclave memory on our SGXv1 machine */
#define HD_EPC_USABLE_MB     93

#define HD_STASH_META_SIZE    20   /* sizeof(HdStashMeta) on x86-64 GCC       */
#define HD_STASH_PAYLOAD_SIZE HD_INDEX_BLOCK_SIZE  /* sizeof(HdStashPayload) */
#define HD_STASH_SLOT_SIZE    (HD_STASH_META_SIZE + HD_STASH_PAYLOAD_SIZE)

/* mailbox self-test */
#define HD_SELFTEST_MAGIC    0xCAFE1234

/* volume-hiding */
/* N=100K legacy and current active cap HD_MAX_SUBTREES = 256. GloVe-1M
 * projection is 250..400 sub-trees, so the upper estimate needs a
 * separate cap audit before 1M runs. SIFT-1M needs a separate audit.
 * Overridable via -DHD_MAX_SUBTREES=<n> for N-scale sweeps above 308K. */
#ifndef HD_MAX_SUBTREES
#define HD_MAX_SUBTREES      256
#endif

/* Volume-hiding unified-dispatcher sizing.  g_vh_pending_real and
 * slot tables in hd_pipeline.cpp are dimensioned by these constants.
 * At N=100K observed max H[t]=56 and sum H[t]=2103; bounds carry
 * headroom for moderate N scaling.  Exceeded values fire FATAL at
 * hd_pipeline_build_vh_slots or in the Phase 1 real-buffering path. */
#ifndef HD_VH_MAX_H_PER_ST
#define HD_VH_MAX_H_PER_ST   96                          /* per-sub-tree schedule cap; bumped from 64 for N=308K (s=7 max=80) */
#endif
#ifndef HD_VH_MAX_SUM_H
#define HD_VH_MAX_SUM_H      4096                        /* total schedule cap */
#endif

/* VH amortisation: HD_VH_AMORT enables runtime-scaled VH schedules.
 * The schedule constructor returns the full unamortised H[t] envelope;
 * runtime alpha selects whether to scale it. When alpha<100, real demand
 * exceeding the active per-sub-tree budget is silently dropped and
 * counted; the drop is invisible to the SGX bus-trace adversary
 * (dispatcher emits H_alpha[t] slots regardless, hd_vh_select_staged_probe
 * is constant-time over the staging array). Drop count is exposed via
 * hd_pipeline_vh_amort_get_stats and reported per run alongside recall.
 * When alpha=100, overflow is FATAL -- it indicates a schedule-constructor
 * bug. */
#ifndef HD_VH_AMORT
#define HD_VH_AMORT 0
#endif

/* Primary bucket id space: indexed by (table * 2^K + LSH_hash). Used as
 * the loop bound for the split_root CMOV scan in hd_index_resolve_bucket.
 * Scaling note for future audits: the resolver root scan runs once per probe
 * with this many iterations, so growing HD_L or HD_K materially increases
 * Phase 1 cost. */
#define HD_MAX_PRIMARY_BUCKETS (HD_L * (1u << HD_K))  /* 51,200 at L=25,K=11 */
/* Leaf bucket id space — superset of primary ids. Newly-allocated split
 * sub-bucket ids start at HD_MAX_PRIMARY_BUCKETS and are dense from there.
 * Bumped from 51,200 to give 14,336 headroom; generator FATALs if exceeded.
 * Overridable via -DHD_MAX_BUCKETS=<n> for N-scale sweeps above 308K. */
#ifndef HD_MAX_BUCKETS
#define HD_MAX_BUCKETS       65536u
#endif

/* Recursive bucket split (design notes).
 * Path 1 fix for s=10 stash overflow: any primary bucket whose content-block
 * count exceeds 256 (size class > 8) is recursively split with fixed random
 * hyperplanes (SPLIT_SEED) until every leaf fits s <= 8.
 *   HD_SPLIT_MAX_DEPTH:  fixed descent depth (every probe runs this many
 *                          CMOV-gated steps; leaves are fixpoints).
 *   HD_SPLIT_MAX_PLANES: static cap on the global split-plane table.
 *   HD_SPLIT_MAX_NODES:  static cap on the global split-node table. */
#define HD_SPLIT_MAX_DEPTH      8u
#ifndef HD_SPLIT_MAX_PLANES
#define HD_SPLIT_MAX_PLANES  1024u
#endif
#ifndef HD_SPLIT_MAX_NODES
#define HD_SPLIT_MAX_NODES   2048u
#endif

/* Session B: EPC-resident pools for rORAM per-sub-tree stash and posmap.
 * Declared as static arrays in Enclave.cpp (no dynamic allocation in the
 * enclave per §3.5). Bump-allocated per sub-tree inside handle_pipeline_test
 * and handle_vh_test, reset at the start of each handler.
 *
 * N=1M derivation (updated to the
 * calibrated pool on the evaluation host):
 *   At GloVe-1M, projected n_subtrees ~250-400 (E11_N1M).
 *   Upper-bound stash slot total at N=1M projected n_sub_per_class ~101,072.
 *   Fast HD_STASH_POOL_SLOTS=134,592 and VH HD_STASH_POOL_SLOTS=148,816
 *   match the generated fixture pool_sum values at K=8 N=308K after
 *   fast-mode cap trim (s=8 2000->1424, s=10 4096->1280). At
 *   HD_STASH_SLOT_SIZE = 497 bytes/slot for glove100, these allocate
 *   63.79 MiB (fast) and 70.54 MiB (VH) of EPC pool.
 * The runtime guard in pipe_alloc_stash FATALs on overflow rather than
 * silently truncating.
 *
 * Stash storage layout (post-C2): the pool is split into paired arrays
 * pipe_stash_meta_pool[HD_STASH_POOL_SLOTS] + pipe_stash_payload_pool
 * [HD_STASH_POOL_SLOTS], advanced lockstep by a single offset counter.
 * At glove100, per-slot footprint is HD_STASH_SLOT_SIZE = 20 B (meta)
 * + 477 B (payload) = 497 B, vs the pre-C2 488 B HdStashSlot. Net pool
 * footprint at HD_STASH_POOL_SLOTS=134592 is 63.79 MiB (70.54 MiB when
 * HD_VH_AMORT selects 148816 slots).
 *
 * Posmap pool sizing: total range count across all sub-trees is bounded
 * above by the LSH geometry (L * 2^K) regardless of N, because each
 * non-empty bucket maps to exactly one sub-tree range. HD_POSMAP_POOL_ENTRIES
 * is therefore the exact hard ceiling, not a soft margin. */
/* --- Cost-decomposition build-flag matrix ----------------------- */
/* HD_NO_ORAM     : query path bypasses rORAM and Circuit ORAM    */
/* HD_NO_CMOV     : oblivious primitives use branched if/memcpy   */
/* HD_NO_BITONIC  : sort sites use qsort instead of bitonic       */
/* Setting none yields the deployed configuration.                 */

#ifdef HD_SINGLY_OBLIVIOUS
#  ifndef HD_NO_CMOV
#    define HD_NO_CMOV
#  endif
#  ifndef HD_NO_BITONIC
#    define HD_NO_BITONIC
#  endif
#endif

#ifdef HD_PLAINTEXT_BASELINE
#  ifndef HD_NO_ORAM
#    define HD_NO_ORAM
#  endif
#endif

#if HD_RETURN_PAYLOAD && (defined(HD_NO_ORAM) || defined(HD_NO_CMOV))
#error "HD_RETURN_PAYLOAD requires Data ORAM and oblivious CMOV primitives"
#endif

#ifndef HD_FETCH_BULK_INSERT
#  if defined(HD_NO_CMOV) || defined(HD_NO_ORAM)
#    define HD_FETCH_BULK_INSERT 0
#  else
#    define HD_FETCH_BULK_INSERT 1
#  endif
#endif
#ifndef HD_OR_COMPACT_TEST
#define HD_OR_COMPACT_TEST 0
#endif

/* SSE2 16-byte CMOV primitives for hd_cmov_buf and hd_cswap_buf.
 * SSE2 is x86-64 baseline ISA - no per-function attribute, no
 * frequency-licence downclock, no vzeroupper required. Default ON;
 * flip to 0 for scalar-fallback debugging.
 * Threat model: SSE2 instructions used (pand, pandn, por, pxor,
 * movdqu) have data-independent latency on Skylake/Coffee Lake.
 * Loop bounds remain a public function of `len` parameter. DRAM
 * access pattern unchanged from scalar path. */
#ifndef HD_SSE2_CMOV
#define HD_SSE2_CMOV 1
#endif
/* AVX2 VPBLENDVB 32-byte stride. Build with -DHD_AVX2_CMOV=1 -mavx2 */
#ifndef HD_AVX2_CMOV
#define HD_AVX2_CMOV 0
#endif
#if HD_AVX2_CMOV
#undef  HD_SSE2_CMOV
#define HD_SSE2_CMOV 0
#endif

#ifndef HD_BE_INTRA_PARALLEL
#define HD_BE_INTRA_PARALLEL 0
#endif

/* BatchEvict Pass 2 groups this many public bucket indices per stash scan.
 * compute_rng_buckets emits nb = min(2^level, 2 * range_size) buckets for
 * the eviction range, so at the default power-of-two geometry G=4 divides
 * every non-trivial steady-state level count and leaves only the public
 * small-level partial groups. The added node scratch is
 * G * HD_INDEX_NODE_PT_SIZE plus small uint32 arrays; hd_roram.cpp guards
 * the resulting stack frame against StackMaxSize = 0x80000 with the existing
 * 64 KiB call-frame/spill reserve. */
#ifndef HD_BE_PASS2_GROUP_BUCKETS
#define HD_BE_PASS2_GROUP_BUCKETS 4u
#endif

#if HD_BE_PASS2_GROUP_BUCKETS < 1u
#error "HD_BE_PASS2_GROUP_BUCKETS must be at least 1."
#endif

#ifndef HD_BE_INTRA_PARALLEL_MIN_S
#define HD_BE_INTRA_PARALLEL_MIN_S 6   /* s >= 6 uses parallel BE Pass 2 */
#endif

#ifndef HD_BE_INTRA_PARALLEL_MAX_S
#define HD_BE_INTRA_PARALLEL_MAX_S HD_MAX_SIZE_CLASS
#endif

#ifndef HD_EXTRACT_INTRA_PARALLEL
#define HD_EXTRACT_INTRA_PARALLEL 0
#endif

#ifndef HD_EXTRACT_INTRA_PARALLEL_MIN_S
#define HD_EXTRACT_INTRA_PARALLEL_MIN_S 6   /* s >= 6 uses parallel EXTRACT Pass 2 */
#endif

#ifndef HD_EXTRACT_INTRA_PARALLEL_MAX_S
#define HD_EXTRACT_INTRA_PARALLEL_MAX_S HD_MAX_SIZE_CLASS
#endif

#ifndef HD_EXTRACT_CHUNK
#define HD_EXTRACT_CHUNK 64u   /* p-slots grabbed per fetch_add in EXTRACT Pass 2 parallel */
#endif

/* ORCompact path inside hd_roram_extract_candidates.
 * When set, replaces the brute-force/parallel Pass 2 with an
 * order-preserving oblivious compaction. Fast-mode only;
 * VH mode (n_pairs > HD_EXTRACT_OC_FAST_MAX) falls through to
 * the existing parallel path.
 */
#define HD_EXTRACT_OR_COMPACT 1

/* Power of two. Upper bound on working_set under fast-mode caps_v3.
 * stash_capacity_max * HD_C = 4096 * 16 = 65536 at T1 N=308K K=8.
 * If n_pairs exceeds this (e.g. VH mode), the OC path falls through.
 */
#ifndef HD_EXTRACT_OC_FAST_MAX
#define HD_EXTRACT_OC_FAST_MAX 65536u
#endif

/* Derived from scripts/gen_pipeline_test_data.py:53-65 and
 * Enclave/hd_roram.h:41-52:
 *   fast peak s=8:  stash_caps[8]=1424 + fetched[8]=6755
 *                   => next_pow2(8179)=8192.
 *   VH peak s=10:   vh_stash_caps[10]=4096 + fetched[10]=6755
 *                   => next_pow2(10851)=16384. */
#ifndef HD_BULK_SCRATCH_SLOTS_MAX
#if HD_VH_AMORT
#define HD_BULK_SCRATCH_SLOTS_MAX   8192u
#else
#define HD_BULK_SCRATCH_SLOTS_MAX   8192u
#endif
#endif

/* Derived from scripts/gen_pipeline_test_data.py:647
 * pool_sum=sum(st['stash_cap'] for st in subtrees):
 *   stash_caps fixture pool_sum=134592.
 *   vh_stash_caps fixture pool_sum=148816. */
#if HD_VH_AMORT
#ifndef HD_STASH_POOL_SLOTS
#define HD_STASH_POOL_SLOTS 127312u
#endif
#else
#ifndef HD_STASH_POOL_SLOTS
#define HD_STASH_POOL_SLOTS 82000u
#endif
#endif
#define HD_POSMAP_POOL_ENTRIES  HD_MAX_BUCKETS

/* Pipeline compile-time bounds - derived from HD_N_VECTORS by default;
 * overridable per-build via -DHD_MAX_DATA_D=<d> / -DHD_MAX_DATA_N=<n>.
 *
 *   HD_MAX_DATA_D = ceil(log2(HD_N_VECTORS))
 *   HD_MAX_DATA_N = 1 << HD_MAX_DATA_D = next_pow2(HD_N_VECTORS)
 *
 * N=308K GloVe reference (default HD_DATASET=GLOVE100): D=19, N=524288.
 * N=650K SGXv1 server-class point: D=20, N=1048576.
 *
 * HD_BE_SORT_CAP = 16,384 to cover larger W at higher size classes;
 * conservative pending W_max measurement at N=1M.
 *
 * Paired with runtime traps in Enclave.cpp (error codes -2..-4). */
#ifndef HD_MAX_DATA_D
#  if   HD_N_VECTORS <= (1u << 10)
#    define HD_MAX_DATA_D 10
#  elif HD_N_VECTORS <= (1u << 11)
#    define HD_MAX_DATA_D 11
#  elif HD_N_VECTORS <= (1u << 12)
#    define HD_MAX_DATA_D 12
#  elif HD_N_VECTORS <= (1u << 13)
#    define HD_MAX_DATA_D 13
#  elif HD_N_VECTORS <= (1u << 14)
#    define HD_MAX_DATA_D 14
#  elif HD_N_VECTORS <= (1u << 15)
#    define HD_MAX_DATA_D 15
#  elif HD_N_VECTORS <= (1u << 16)
#    define HD_MAX_DATA_D 16
#  elif HD_N_VECTORS <= (1u << 17)
#    define HD_MAX_DATA_D 17
#  elif HD_N_VECTORS <= (1u << 18)
#    define HD_MAX_DATA_D 18
#  elif HD_N_VECTORS <= (1u << 19)
#    define HD_MAX_DATA_D 19
#  elif HD_N_VECTORS <= (1u << 20)
#    define HD_MAX_DATA_D 20
#  elif HD_N_VECTORS <= (1u << 21)
#    define HD_MAX_DATA_D 21
#  elif HD_N_VECTORS <= (1u << 22)
#    define HD_MAX_DATA_D 22
#  elif HD_N_VECTORS <= (1u << 23)
#    define HD_MAX_DATA_D 23
#  elif HD_N_VECTORS <= (1u << 24)
#    define HD_MAX_DATA_D 24
#  elif HD_N_VECTORS <= (1u << 25)
#    define HD_MAX_DATA_D 25
#  elif HD_N_VECTORS <= (1u << 26)
#    define HD_MAX_DATA_D 26
#  elif HD_N_VECTORS <= (1u << 27)
#    define HD_MAX_DATA_D 27
#  elif HD_N_VECTORS <= (1u << 28)
#    define HD_MAX_DATA_D 28
#  elif HD_N_VECTORS <= (1u << 29)
#    define HD_MAX_DATA_D 29
#  elif HD_N_VECTORS <= (1u << 30)
#    define HD_MAX_DATA_D 30
#  else
#    error "HD_N_VECTORS exceeds the 2^30 derivation range; extend the cascade in hd_params.h."
#  endif
#endif
#ifndef HD_MAX_DATA_N
#define HD_MAX_DATA_N     (1u << HD_MAX_DATA_D)  /* Circuit ORAM block-count upper bound */
#endif

#if (HD_MAX_DATA_N & (HD_MAX_DATA_N - 1u)) != 0u
#error "HD_MAX_DATA_N must be a power of two"
#endif
#if HD_MAX_DATA_N < HD_N_VECTORS
#error "HD_MAX_DATA_N must be >= HD_N_VECTORS (cascade undersizing bug)"
#endif

/* Sharded data ORAM: HD_DATA_SHARD_N must be a power of two so that the
 * Circuit-ORAM bitonic-style internal addressing and the PRF-driven leaf
 * selection work.  The dataset-fit invariant -- that no shard receives
 * more reals than HD_DATA_SHARD_N entries -- is enforced at build time
 * by the runtime FATAL in hd_coram_shards_build (regenerate the key on
 * an unlucky partition).  Tree storage is host DRAM (see
 * Enclave/hd_coram_shards.h). */
#if (HD_DATA_SHARD_N & (HD_DATA_SHARD_N - 1u)) != 0u
#error "HD_DATA_SHARD_N must be a power of two"
#endif
#define HD_BE_SORT_CAP    16384u   /* N=100K legacy sort cap: 8192 */
#define HD_MAX_CAND_CAP   262144   /* Hardcoded because the C preprocessor lacks a portable next_pow2; #if guard below enforces HD_MAX_CAND_CAP >= HD_L * HD_ELL * HD_PROBE_EXTRACT_CAP; substitute the next power of two if it fires. */

/* Phase 1 per-probe extract cap.
 *
 * Two semantics depending on pipeline mode (hd_pipeline_phase1):
 *   Fast mode (vh_schedule == NULL): per-probe cap is
 *     min(st->range_size * HD_C, HD_PROBE_EXTRACT_CAP) at the
 *     probe site. The adaptive term (range_size * HD_C) is the
 *     true per-size-class maximum; the constant term clamps the
 *     top of the curve so the total candidate volume over all
 *     HD_L * HD_ELL probes fits in HD_MAX_CAND_CAP. Both operands of the min
 *     are public (range_size leaks via ReadRange DRAM traffic;
 *     the cap is a compile-time constant), so no new leakage.
 *   VH mode (vh_schedule != NULL): per-probe cap is the constant
 *     HD_PROBE_EXTRACT_CAP. Keeps total per-query extract work
 *     independent of which sub-trees the query hits, matching
 *     the volume-hiding property established by the padded
 *     probe schedule.
 *
 * Sized 1024 post-3.5e. Rationale: E26 Python cap sweep at N=100K
 * seed 42 NQ=100 shows recall@10 = 73.90% at cap=1024 vs 74.00%
 * at cap=2048, delta -0.10 pp (within the 0.2 pp run-to-run
 * variance floor).
 * Envelope worst-seed at cap=1024 is 73.90% (seed 42); envelope
 * worst-seed at cap=2048 is 74.00% (seed 42). At s=7
 * (range_size=128), range_size * HD_C = 2048 > 1024, so both
 * fast mode (via the clamp) and VH mode see truncation on s=7
 * probes; smaller size classes are unaffected because
 * range_size * HD_C <= 1024 at s <= 6.
 *
 * The inner CMOV scan in hd_roram_extract_candidates is
 * O(stash_capacity * HD_C * probe_cap); Phase 1 wall time scales
 * linearly in probe_cap. */
#ifndef HD_PROBE_EXTRACT_CAP
#define HD_PROBE_EXTRACT_CAP 1024
#endif

#if (HD_L * HD_ELL * HD_PROBE_EXTRACT_CAP) > HD_MAX_CAND_CAP
#error "HD_MAX_CAND_CAP must cover HD_L * HD_ELL * HD_PROBE_EXTRACT_CAP; raise to next power of two."
#endif

/* Number of background worker TCSs for multi-TCS sub-tree pipeline
 * parallelism.  TCSNum in Enclave.config.xml must equal
 * 1 + HD_N_WORKERS.  Worker w handles every probe whose target
 * sub-tree maps to w under g_subtree_to_worker. */
#define HD_N_WORKERS 7

#endif /* HD_PARAMS_H */
