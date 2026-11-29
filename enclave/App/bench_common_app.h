#ifndef BENCH_COMMON_APP_H
#define BENCH_COMMON_APP_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <vector>
#include <pthread.h>
#include <sys/mman.h>
#include "sgx_urts.h"
#include "Enclave_u.h"

static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
void ocall_print_string(const char *str) { fprintf(stderr, "[enclave] %s\n", str); }

static sgx_enclave_id_t g_eid;
static void create_enclave(const char *path) {
    sgx_launch_token_t tok = {0};
    int updated = 0;
    sgx_status_t r = sgx_create_enclave(path, 0, &tok, &updated, &g_eid, NULL);
    if (r != SGX_SUCCESS) { fprintf(stderr, "sgx_create_enclave failed 0x%x\n", r); exit(2); }
}
static void *big_alloc(size_t n) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(3); }
    return p;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
#endif
