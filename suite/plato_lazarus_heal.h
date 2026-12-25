/*
 * plato_lazarus_heal.h — S8 PLATO-DB × XENO-LAZARUS algebraic CRC-32C self-healing.
 *
 * Clean-room ISO C99 implementation matching xeno-db/suite/xenodb_omega.h
 * (xdb_crc32c, Castagnoli 0x82F63B78u) and xeno-osfs/core/xeno_crc32c_heal.h.
 *
 * Recovers up to 4 corrupted/erased byte positions inside a PlatoTile in-place
 * via exact GF(2)^32 Gaussian elimination over the linear zero-byte CRC-32C
 * transition matrix S^d, verifying the restored tile CRC equals tile->crc32c.
 */
#ifndef XENO_PLATO_LAZARUS_HEAL_H
#define XENO_PLATO_LAZARUS_HEAL_H

#include <stddef.h>
#include <stdint.h>
#include "plato_db.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t cols[32];
} PlatoGf2Mat32;

static inline uint32_t plato_crc32c_step0(uint32_t s) {
    for (int k = 0; k < 8; k++) {
        uint32_t mask = 0u - (s & 1u);
        s = (s >> 1) ^ (XDB_OMEGA_CRC32C_POLY & mask);
    }
    return s;
}

static inline PlatoGf2Mat32 plato_gf2_id(void) {
    PlatoGf2Mat32 m;
    for (int j = 0; j < 32; j++) m.cols[j] = (1u << j);
    return m;
}

static inline uint32_t plato_gf2_mat_vec(const PlatoGf2Mat32 *m, uint32_t v) {
    uint32_t out = 0u;
    while (v) {
        int j = 0;
        uint32_t lsb = v & (0u - v);
        while (((lsb >> j) & 1u) == 0u) j++;
        out ^= m->cols[j];
        v ^= lsb;
    }
    return out;
}

static inline PlatoGf2Mat32 plato_gf2_mat_mul(const PlatoGf2Mat32 *a, const PlatoGf2Mat32 *b) {
    PlatoGf2Mat32 c;
    for (int j = 0; j < 32; j++) {
        c.cols[j] = plato_gf2_mat_vec(a, b->cols[j]);
    }
    return c;
}

static inline PlatoGf2Mat32 plato_crc32c_zero_mat(void) {
    PlatoGf2Mat32 s;
    for (int j = 0; j < 32; j++) s.cols[j] = plato_crc32c_step0(1u << j);
    return s;
}

static inline PlatoGf2Mat32 plato_crc32c_zero_pow(uint64_t d) {
    PlatoGf2Mat32 base = plato_crc32c_zero_mat();
    PlatoGf2Mat32 acc = plato_gf2_id();
    while (d > 0u) {
        if (d & 1u) acc = plato_gf2_mat_mul(&acc, &base);
        d >>= 1;
        if (d > 0u) base = plato_gf2_mat_mul(&base, &base);
    }
    return acc;
}

/*
 * Heal k in [1..4] distinct byte offsets inside buf[0..len-1] so that
 * xdb_crc32c(buf, len) == target_crc.
 * Returns 0 on exact verified recovery, -1 on bad args, -2 if rank-deficient.
 */
static inline int plato_crc32c_heal_4bytes(
    uint8_t *buf, size_t len, uint32_t target_crc,
    const size_t *offsets, size_t k) {
    if (!buf || !offsets || len == 0u || k == 0u || k > 4u) return -1;
    for (size_t i = 0; i < k; i++) {
        if (offsets[i] >= len) return -1;
        for (size_t j = i + 1u; j < k; j++) {
            if (offsets[i] == offsets[j]) return -1;
        }
    }

    uint32_t cur = xdb_crc32c(buf, len);
    uint32_t rhs = cur ^ target_crc;
    if (rhs == 0u) return 0;

    size_t nvars = k * 8u;
    uint32_t cols[32];
    for (size_t i = 0; i < k; i++) {
        uint64_t trailing = (uint64_t)(len - 1u - offsets[i]);
        PlatoGf2Mat32 sd = plato_crc32c_zero_pow(trailing);
        for (int bit = 0; bit < 8; bit++) {
            uint32_t e0 = plato_crc32c_step0(1u << bit);
            cols[i * 8u + (size_t)bit] = plato_gf2_mat_vec(&sd, e0);
        }
    }

    uint32_t rows[32];
    for (int r = 0; r < 32; r++) {
        uint32_t m = 0u;
        for (size_t c = 0; c < nvars; c++) {
            if ((cols[c] >> r) & 1u) m |= (1u << c);
        }
        rows[r] = m;
    }

    int pivot_col[32];
    for (int i = 0; i < 32; i++) pivot_col[i] = -1;
    int rank = 0;
    for (size_t c = 0; c < nvars && rank < 32; c++) {
        int piv = -1;
        for (int r = rank; r < 32; r++) {
            if ((rows[r] >> c) & 1u) { piv = r; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            uint32_t tr = rows[rank]; rows[rank] = rows[piv]; rows[piv] = tr;
            uint32_t b0 = (rhs >> rank) & 1u;
            uint32_t b1 = (rhs >> piv) & 1u;
            if (b0 != b1) rhs ^= (1u << rank) | (1u << piv);
        }
        for (int r = 0; r < 32; r++) {
            if (r != rank && ((rows[r] >> c) & 1u)) {
                rows[r] ^= rows[rank];
                if ((rhs >> rank) & 1u) rhs ^= (1u << r);
            }
        }
        pivot_col[rank] = (int)c;
        rank++;
    }

    for (int r = rank; r < 32; r++) {
        if ((rhs >> r) & 1u) return -2;
    }

    uint32_t x = 0u;
    for (int r = rank - 1; r >= 0; r--) {
        if ((rhs >> r) & 1u) x |= (1u << pivot_col[r]);
    }

    for (size_t i = 0; i < k; i++) {
        uint8_t delta = (uint8_t)((x >> (i * 8u)) & 0xFFu);
        buf[offsets[i]] ^= delta;
    }

    if (xdb_crc32c(buf, len) != target_crc) {
        for (size_t i = 0; i < k; i++) {
            uint8_t delta = (uint8_t)((x >> (i * 8u)) & 0xFFu);
            buf[offsets[i]] ^= delta;
        }
        return -2;
    }
    return 0;
}

static inline int plato_tile_heal_bytes(
    float *traces, const PlatoTile *tile, const size_t *byte_offsets, size_t k) {
    if (!traces || !tile) return -1;
    uint8_t *base = (uint8_t *)(traces + tile->start * PLATO_DIM);
    size_t len = (tile->end - tile->start) * PLATO_DIM * sizeof(float);
    return plato_crc32c_heal_4bytes(base, len, tile->crc32c, byte_offsets, k);
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_PLATO_LAZARUS_HEAL_H */
