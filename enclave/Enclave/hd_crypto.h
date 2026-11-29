/*
 * hd_crypto.h — AES-GCM-128 encrypt/decrypt for ORAM nodes.
 * Ciphertext layout: [IV (12B)] [ciphertext] [tag (16B)]
 * AAD binds ciphertext to tree position to prevent swap attacks.
 */
#ifndef HD_CRYPTO_H
#define HD_CRYPTO_H

#include "sgx_tcrypto.h"
#include "sgx_trts.h"
#include "ipp/ippcp.h"
#include "hd_params.h"
#include <string.h>

/* Encrypt plaintext into out. out needs plaintext_len + HD_AUTH_OVERHEAD bytes. */
static inline sgx_status_t hd_encrypt_node(
    const sgx_aes_gcm_128bit_key_t *key,
    const uint8_t *plaintext, uint32_t plaintext_len,
    uint8_t *out,
    const uint8_t *aad, uint32_t aad_len)
{
    sgx_status_t ret;

    /* fresh 12-byte IV from hardware RNG */
    uint8_t *iv = out;
    ret = sgx_read_rand(iv, HD_IV_SIZE);
    if (ret != SGX_SUCCESS) return ret;

    uint8_t *ct  = out + HD_IV_SIZE;
    uint8_t *tag = out + HD_IV_SIZE + plaintext_len;

    ret = sgx_rijndael128GCM_encrypt(
        key,
        plaintext, plaintext_len,
        ct,
        iv, HD_IV_SIZE,
        aad, aad_len,
        (sgx_aes_gcm_128bit_tag_t *)tag);
    return ret;
}

/* Decrypt in-place. in layout: [IV (12B)] [ciphertext (ct_len B)] [tag (16B)].
 * Returns SGX_ERROR_MAC_MISMATCH if tampered. */
static inline sgx_status_t hd_decrypt_node(
    const sgx_aes_gcm_128bit_key_t *key,
    const uint8_t *in, uint32_t ct_len,
    uint8_t *plaintext,
    const uint8_t *aad, uint32_t aad_len)
{
    const uint8_t *iv  = in;
    const uint8_t *ct  = in + HD_IV_SIZE;
    const uint8_t *tag = in + HD_IV_SIZE + ct_len;

    sgx_status_t ret = sgx_rijndael128GCM_decrypt(
        key,
        ct, ct_len,
        plaintext,
        iv, HD_IV_SIZE,
        aad, aad_len,
        (const sgx_aes_gcm_128bit_tag_t *)tag);
    return ret;
}

/* IPP-cached variants.  Use these when the sub-tree state carries
 * a persistent ippsAES_GCMState initialised once at hd_roram_init.
 * Given identical (key, IV, AAD, plaintext) inputs these produce
 * bit-identical [IV|ct|tag] output on hd_encrypt_node_ipp, and
 * recover the same plaintext on hd_decrypt_node_ipp. In normal use
 * the IV is freshly drawn from sgx_read_rand on every call, so
 * successive ciphertexts of the same plaintext differ. The only
 * semantic difference from hd_encrypt_node / hd_decrypt_node is
 * that the AES round-key schedule is cached across calls instead
 * of rebuilt per call. */
static inline sgx_status_t hd_encrypt_node_ipp(
    IppsAES_GCMState *state,
    const uint8_t *plaintext, uint32_t plaintext_len,
    uint8_t *out,
    const uint8_t *aad, uint32_t aad_len)
{
    uint8_t *iv  = out;
    uint8_t *ct  = out + HD_IV_SIZE;
    uint8_t *tag = out + HD_IV_SIZE + plaintext_len;

    sgx_status_t ret = sgx_read_rand(iv, HD_IV_SIZE);
    if (ret != SGX_SUCCESS) return ret;

    IppStatus rc;
    rc = ippsAES_GCMStart(iv, HD_IV_SIZE, aad, (int)aad_len, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;

    rc = ippsAES_GCMEncrypt(plaintext, ct, (int)plaintext_len, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;

    rc = ippsAES_GCMGetTag(tag, HD_TAG_SIZE, state);
    return (rc == ippStsNoErr) ? SGX_SUCCESS : SGX_ERROR_UNEXPECTED;
}

#ifdef FIX_IV
#include "hd_fatal.h"
/* Nonce is injective in (node, write version) for the lifetime of a key.
 * Counters must never be reset while retaining the key. Overflow aborts. */
static inline sgx_status_t hd_encrypt_node_counter_ipp(
    IppsAES_GCMState *state, const uint8_t *plaintext, uint32_t plaintext_len,
    uint8_t *out, const uint8_t *aad, uint32_t aad_len,
    uint32_t node, uint64_t version) {
    uint8_t iv[12];
    memcpy(iv, &node, 4); memcpy(iv+4, &version, 8);
    memcpy(out, iv, 12);
    IppStatus rc = ippsAES_GCMStart(iv, 12, aad, (int)aad_len, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;
    rc = ippsAES_GCMEncrypt(plaintext, out+12, (int)plaintext_len, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;
    rc = ippsAES_GCMGetTag(out+12+plaintext_len, 16, state);
    return rc == ippStsNoErr ? SGX_SUCCESS : SGX_ERROR_UNEXPECTED;
}
static inline uint64_t hd_next_version(uint64_t *v) {
    if (*v == UINT64_MAX) HD_FATAL("node_version_exhausted");
    return ++*v;
}
#endif

static inline sgx_status_t hd_decrypt_node_ipp(
    IppsAES_GCMState *state,
    const uint8_t *in, uint32_t ct_len,
    uint8_t *plaintext,
    const uint8_t *aad, uint32_t aad_len)
{
    const uint8_t *iv  = in;
    const uint8_t *ct  = in + HD_IV_SIZE;
    const uint8_t *tag = in + HD_IV_SIZE + ct_len;

    IppStatus rc;
    rc = ippsAES_GCMStart(iv, HD_IV_SIZE, aad, (int)aad_len, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;

    rc = ippsAES_GCMDecrypt(ct, plaintext, (int)ct_len, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;

    uint8_t computed_tag[HD_TAG_SIZE];
    rc = ippsAES_GCMGetTag(computed_tag, HD_TAG_SIZE, state);
    if (rc != ippStsNoErr) return SGX_ERROR_UNEXPECTED;

    /* Constant-time tag compare.  IPP does not verify the tag
     * inside Decrypt; the caller compares the computed tag against
     * the tag embedded in the ciphertext.  XOR-accumulate avoids
     * the early-return leak of a data-dependent branch. */
    uint8_t diff = 0;
    for (int i = 0; i < HD_TAG_SIZE; i++) diff |= computed_tag[i] ^ tag[i];
    return (diff == 0) ? SGX_SUCCESS : SGX_ERROR_MAC_MISMATCH;
}

/* Pack AAD for rORAM: sub_tree_id(2B) | level(1B) | node_index(4B).
 * buf must be at least HD_AAD_SIZE (7) bytes. */
static inline void hd_build_aad(
    uint8_t *buf,
    uint16_t sub_tree_id, uint8_t level, uint32_t node_index)
{
    buf[0] = (uint8_t)(sub_tree_id & 0xFF);
    buf[1] = (uint8_t)(sub_tree_id >> 8);
    buf[2] = level;
    buf[3] = (uint8_t)(node_index & 0xFF);
    buf[4] = (uint8_t)((node_index >> 8) & 0xFF);
    buf[5] = (uint8_t)((node_index >> 16) & 0xFF);
    buf[6] = (uint8_t)((node_index >> 24) & 0xFF);
}

#endif /* HD_CRYPTO_H */
