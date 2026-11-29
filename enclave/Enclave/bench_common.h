#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "hd_params.h"
#include "hd_bandwidth.h"

static inline uint64_t bench_xs(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}
#endif
