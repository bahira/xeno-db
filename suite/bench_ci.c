#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xenodb_omega.h"
#include "plato_db.h"
#include "plato_lazarus_heal.h"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
static float rand_f(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return (float)((double)(x >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

int main(void) {
    /* 1. S7 XENO-DB-OMEGA-OLAP exact Top-K */
    const size_t N_S7 = 65536;
    const size_t K_S7 = 16;
    float *col = (float *)malloc(N_S7 * sizeof(float));
    if (!col) return 2;
    for (size_t i = 0; i < N_S7; i++) {
        col[i] = (i / 256 == 137) ? (100.0f + rand_f()) : (rand_f() * 2.0f);
    }
    XdbOmegaTile *otiles = NULL;
    size_t n_otiles = 0;
    if (xdb_omega_build_tiles(col, N_S7, 256, &otiles, &n_otiles) != 0) return 2;
    XdbTopKItem top[16];
    XdbOmegaStats ost;
    double t0 = now_us();
    int rc7 = xenodb_topk_certified(col, otiles, n_otiles, K_S7, 1, top, &ost);
    double s7_us = now_us() - t0;
    free(otiles);
    free(col);
    if (rc7 != 0 || ost.crc_errors != 0) return 3;

    /* 2. S8 PLATO-DB dual-bound query + CRC32C check */
    const size_t N_P = 8192;
    float *traces = (float *)malloc(N_P * PLATO_DIM * sizeof(float));
    float *backup = (float *)malloc(N_P * PLATO_DIM * sizeof(float));
    if (!traces || !backup) return 2;
    for (size_t i = 0; i < N_P; i++) {
        float base = (i / PLATO_TILE == 42) ? 3.5f : -0.3f;
        for (int d = 0; d < PLATO_DIM; d++) {
            traces[i * PLATO_DIM + d] = base + 0.05f * rand_f();
        }
    }
    memcpy(backup, traces, N_P * PLATO_DIM * sizeof(float));

    PlatoDB db;
    if (plato_db_build(traces, N_P, 0, &db) != 0) return 4;

    float q[PLATO_DIM];
    for (int d = 0; d < PLATO_DIM; d++) q[d] = 0.25f;

    size_t idx[8], bf_idx[8];
    float sc[8], bf_sc[8];
    PlatoStats pst;
    t0 = now_us();
    int rcp = plato_db_query_topk(&db, q, 8, idx, sc, &pst);
    double s8_us = now_us() - t0;
    if (rcp != 0 || pst.crc_errors != 0) return 5;

    /* Brute force oracle */
    t0 = now_us();
    size_t filled = 0;
    for (size_t i = 0; i < N_P; i++) {
        float v = (float)plato_dot64(q, traces + i * PLATO_DIM);
        if (filled < 8) {
            size_t pos = filled++;
            bf_sc[pos] = v; bf_idx[pos] = i;
            while (pos > 0 && (bf_sc[pos] > bf_sc[pos - 1] || (bf_sc[pos] == bf_sc[pos - 1] && bf_idx[pos] < bf_idx[pos - 1]))) {
                float ts = bf_sc[pos]; bf_sc[pos] = bf_sc[pos - 1]; bf_sc[pos - 1] = ts;
                size_t ti = bf_idx[pos]; bf_idx[pos] = bf_idx[pos - 1]; bf_idx[pos - 1] = ti;
                pos--;
            }
        } else if (v > bf_sc[7] || (v == bf_sc[7] && i < bf_idx[7])) {
            size_t pos = 7;
            bf_sc[pos] = v; bf_idx[pos] = i;
            while (pos > 0 && (bf_sc[pos] > bf_sc[pos - 1] || (bf_sc[pos] == bf_sc[pos - 1] && bf_idx[pos] < bf_idx[pos - 1]))) {
                float ts = bf_sc[pos]; bf_sc[pos] = bf_sc[pos - 1]; bf_sc[pos - 1] = ts;
                size_t ti = bf_idx[pos]; bf_idx[pos] = bf_idx[pos - 1]; bf_idx[pos - 1] = ti;
                pos--;
            }
        }
    }
    double bf_us = now_us() - t0;
    int s8_exact = (memcmp(idx, bf_idx, 8 * sizeof(size_t)) == 0) ? 1 : 0;
    if (!s8_exact) return 6;

    /* 3. S8 x XENO-LAZARUS: inject 4 scattered byte corruptions into tile 42 and heal in-place */
    const size_t tile_id = 42;
    size_t tile_bytes = (db.tiles[tile_id].end - db.tiles[tile_id].start) * PLATO_DIM * sizeof(float);
    uint8_t *tptr = (uint8_t *)(traces + db.tiles[tile_id].start * PLATO_DIM);
    int healed = 0;
    const int trials = 20;
    double heal_t0 = now_us();
    for (int tr = 0; tr < trials; tr++) {
        size_t base = (size_t)((tr * 733 + 17) % (tile_bytes - 4));
        size_t offs[4] = { base, base + 1, base + 2, base + 3 };
        for (int b = 0; b < 4; b++) tptr[offs[b]] ^= (uint8_t)(0xA5 ^ (tr * 17 + b * 53));
        if (plato_tile_heal_bytes(traces, &db.tiles[tile_id], offs, 4) == 0 &&
            memcmp(traces, backup, N_P * PLATO_DIM * sizeof(float)) == 0) {
            healed++;
        }
    }
    double heal_avg_us = (now_us() - heal_t0) / (double)trials;

    plato_db_free(&db);
    free(backup);
    free(traces);

    double s7_prune_pct = 100.0 * (double)ost.tiles_pruned / (double)ost.tiles_total;
    double s8_prune_pct = 100.0 * (double)pst.tiles_pruned / (double)pst.tiles_total;
    printf("{\"repo\":\"xeno-db\",\"s7_prune_pct\":%.2f,\"s7_tiles_pruned\":%zu,\"s7_tiles_total\":%zu,\"s7_us\":%.2f,"
           "\"s8_prune_pct\":%.2f,\"s8_tiles_pruned\":%zu,\"s8_tiles_total\":%zu,\"s8_us\":%.2f,\"s8_bf_us\":%.2f,"
           "\"s8_exact\":%d,\"lazarus_healed\":%d,\"lazarus_trials\":%d,\"lazarus_avg_us\":%.2f}\n",
           s7_prune_pct, ost.tiles_pruned, ost.tiles_total, s7_us,
           s8_prune_pct, pst.tiles_pruned, pst.tiles_total, s8_us, bf_us,
           s8_exact, healed, trials, heal_avg_us);
    return (healed == trials) ? 0 : 7;
}
