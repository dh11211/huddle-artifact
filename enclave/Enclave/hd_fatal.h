/*
 * hd_fatal.h — Instrumented enclave aborts.
 *
 * Replaces bare `asm volatile("ud2")` with a print-then-trap macro so
 * that enclave crashes identify which call site fired. Without this,
 * a `ud2` just bubbles up to the host as SGX_ERROR_ENCLAVE_CRASHED
 * (0x1006) with no diagnostic information.
 *
 * Intended as permanent instrumentation. FATAL macros trap on
 * contract violations (stash overflow, worker saturation, crypto
 * tag failure, bounds) that are either impossible under the design
 * or catastrophic if triggered; they remain in paper-eval builds.
 *
 * Usage:
 *   #include "hd_fatal.h"
 *   ...
 *   if (error_condition) HD_FATAL("description of condition");
 *
 * For sites that want to print dynamic values, format first:
 *   char buf[128];
 *   snprintf(buf, sizeof(buf), "stash_overflow rs=%u occ=%u", ...);
 *   HD_FATAL_MSG(buf);
 */

#ifndef HD_FATAL_H
#define HD_FATAL_H

#include "Enclave_t.h"     /* declares ocall_print_string */

#define HD_FATAL(tag) do {                          \
    ocall_print_string("[FATAL] " tag);             \
    asm volatile("ud2");                            \
} while (0)

#define HD_FATAL_MSG(buf) do {                     \
    ocall_print_string(buf);                        \
    asm volatile("ud2");                            \
} while (0)

#endif /* HD_FATAL_H */
