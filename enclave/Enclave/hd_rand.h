#ifndef HD_RAND_H
#define HD_RAND_H

#include <stdint.h>
#include <stdio.h>

#include "hd_fatal.h"
#include "sgx_trts.h"

static inline uint32_t hd_rand_u32_checked(const char *site) {
    uint32_t value = 0;
    sgx_status_t rc = sgx_read_rand((uint8_t *)&value, sizeof(value));
    if (rc != SGX_SUCCESS) {
        char _buf[128];
        snprintf(_buf, sizeof(_buf),
                 "[FATAL] %s sgx_read_rand rc=0x%x",
                 site, (unsigned)rc);
        HD_FATAL_MSG(_buf);
    }
    return value;
}

#endif /* HD_RAND_H */
