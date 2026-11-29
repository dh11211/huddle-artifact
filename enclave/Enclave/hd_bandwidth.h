/* Query-window DRAM byte accounting.
 *
 * Counters are split by worker lane so ORAM hot paths can add public
 * node totals without locked atomics.  The main enclave thread owns the
 * final lane.  Callers reduce the lanes after all query work is drained.
 */
#ifndef HD_BANDWIDTH_H
#define HD_BANDWIDTH_H

#include <stdint.h>
#include "hd_params.h"

#define HD_BW_MAIN_LANE HD_N_WORKERS
#define HD_BW_N_LANES   (HD_N_WORKERS + 1u)

extern volatile uint32_t g_hd_bw_query_active;
extern volatile uint64_t g_hd_bw_bytes_in[HD_BW_N_LANES];
extern volatile uint64_t g_hd_bw_bytes_out[HD_BW_N_LANES];

static inline uint32_t hd_bw_lane_for_worker(uint32_t worker_id) {
    return (worker_id < HD_N_WORKERS) ? worker_id : HD_BW_MAIN_LANE;
}

static inline void hd_bw_count_lane(uint32_t lane,
                                     uint64_t bytes_in,
                                     uint64_t bytes_out) {
    if (g_hd_bw_query_active) {
        g_hd_bw_bytes_in[lane]  += bytes_in;
        g_hd_bw_bytes_out[lane] += bytes_out;
    }
}

static inline void hd_bw_count_worker(uint32_t worker_id,
                                       uint64_t bytes_in,
                                       uint64_t bytes_out) {
    hd_bw_count_lane(hd_bw_lane_for_worker(worker_id),
                      bytes_in, bytes_out);
}

static inline void hd_bw_count_main(uint64_t bytes_in,
                                     uint64_t bytes_out) {
    hd_bw_count_lane(HD_BW_MAIN_LANE, bytes_in, bytes_out);
}

#endif /* HD_BANDWIDTH_H */
