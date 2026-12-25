/*
 * Comprehensive test suite for S8 PLATO-DB:
 *   1. CRC32C 1-bit tamper detection & integrity verification
 *   2. Plato P8 zero-rebuild Adjoint cross-model query (s * Q * R^T) + control
 *   3. J-56 Dream-Logic rank-1 query exclusion (8/8 trap recovery, 0 key mutation)
 *   4. J-55 Certified pruned Dinkelbach ratio Top-1 + negative denominator control
 *   5. Plato P8 Higham polar Procrustes fit (reentrant C99) + held-out adjoint query
 *   6. Plato P8 boilerplate-strip mean pooling (anti-tail_k dilution guard)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "plato_db.h"

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,      \
                    (msg), #cond);                                            \
            return 1;                                                         \
        }                                                                     \
    } while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) {
    return (float)((next_u64() >> 40) * (1.0 / 16777216.0));
}
static float nrand(void) {
    float u = urand();
    if (u < 1e-6f) u = 1e-6f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand());
}

/* Build exact orthogonal matrix R in O(64) via 64 Householder reflections. */
static void make_orthogonal_R(float R[PLATO_DIM * PLATO_DIM]) {
    double M[PLATO_DIM][PLATO_DIM];
    for (int i = 0; i < PLATO_DIM; i++)
        for (int j = 0; j < PLATO_DIM; j++)
            M[i][j] = (i == j) ? 1.0 : 0.0;
    for (int h = 0; h < PLATO_DIM; h++) {
        double v[PLATO_DIM], n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; d++) { v[d] = (double)nrand(); n2 += v[d] * v[d]; }
        double inv = 2.0 / n2;
        for (int col = 0; col < PLATO_DIM; col++) {
            double dot = 0.0;
            for (int r = 0; r < PLATO_DIM; r++) dot += v[r] * M[r][col];
            for (int r = 0; r < PLATO_DIM; r++) M[r][col] -= inv * v[r] * dot;
        }
    }
    for (int i = 0; i < PLATO_DIM; i++)
        for (int j = 0; j < PLATO_DIM; j++)
            R[i * PLATO_DIM + j] = (float)M[i][j];
}

static double cosine64(const float *a, const float *b) {
    double na = plato_norm64(a);
    double nb = plato_norm64(b);
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return plato_dot64(a, b) / (na * nb);
}

int main(void) {
    const size_t N = 16384; /* 256 tiles x 64 traces x 256 B = 4.0 MiB */
    const size_t N_CLUSTERS = 256;
    float *traces = (float *)malloc(N * PLATO_DIM * sizeof(float));
    CHECK(traces != NULL, "malloc traces");

    /* Generate 256 well-separated clusters (matches Plato/XPv4 clustered manifold). */
    float centers[256][PLATO_DIM];
    for (size_t c = 0; c < N_CLUSTERS; c++) {
        double n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; d++) {
            float v = nrand();
            centers[c][d] = v;
            n2 += (double)v * (double)v;
        }
        float inv = 4.0f / (float)sqrt(n2);
        for (int d = 0; d < PLATO_DIM; d++) centers[c][d] *= inv;
    }
    for (size_t i = 0; i < N; i++) {
        size_t c = i / PLATO_TILE;
        for (int d = 0; d < PLATO_DIM; d++) {
            traces[i * PLATO_DIM + d] = centers[c][d] + 0.08f * nrand();
        }
    }

    PlatoDB db;
    CHECK(plato_db_build(traces, N, 0, &db) == 0, "plato_db_build");
    CHECK(db.n_tiles == 256, "db.n_tiles == 256");

    /* 1. CRC32C tamper check */
    CHECK(plato_db_verify_crc(&db) == 0, "clean CRC32C");
    uint32_t saved_bits;
    memcpy(&saved_bits, &traces[17 * PLATO_DIM + 3], 4);
    uint32_t flipped = saved_bits ^ 0x1u;
    memcpy(&traces[17 * PLATO_DIM + 3], &flipped, 4);
    CHECK(plato_db_verify_crc(&db) == 1, "tampered CRC32C detected");
    memcpy(&traces[17 * PLATO_DIM + 3], &saved_bits, 4);
    CHECK(plato_db_verify_crc(&db) == 0, "restored CRC32C");
    printf("[PASS] 1. CRC32C integrity & 1-bit tamper rejection\n");

    /* 2. Plato P8 zero-rebuild Adjoint cross-model query */
    float R[PLATO_DIM * PLATO_DIM];
    make_orthogonal_R(R);
    int adj_hits = 0, unaligned_hits = 0;
    size_t total_pruned = 0, total_tiles = 0;
    for (int qi = 0; qi < 16; qi++) {
        size_t target = (size_t)((qi * 997 + 13) % N);
        const float *k_tgt = traces + target * PLATO_DIM;
        float q_src[PLATO_DIM];
        /* Model-A query lies in rotated space: q_src = k_tgt * R */
        for (int i = 0; i < PLATO_DIM; i++) {
            double acc = 0.0;
            for (int j = 0; j < PLATO_DIM; j++)
                acc += (double)k_tgt[j] * (double)R[j * PLATO_DIM + i];
            q_src[i] = (float)acc;
        }
        size_t brute_idx = 0;
        float brute_sc = -1e30f;
        for (size_t i = 0; i < N; i++) {
            float sc = (float)plato_dot64(k_tgt, traces + i * PLATO_DIM);
            if (sc > brute_sc) { brute_sc = sc; brute_idx = i; }
        }
        size_t top_idx = 0;
        float top_sc = 0.0f;
        PlatoStats st = {0, 0, 0, 0};
        CHECK(plato_db_query_adjoint(&db, q_src, R, 1.0f, 1, &top_idx, &top_sc, &st) == 0, "adjoint query");
        if (top_idx == brute_idx && (top_idx / PLATO_TILE) == (target / PLATO_TILE)) adj_hits++;
        total_pruned += st.tiles_pruned;
        total_tiles += st.tiles_total;

        /* Negative control: unaligned query without R^T */
        size_t raw_idx = 0;
        float raw_sc = 0.0f;
        CHECK(plato_db_query_topk(&db, q_src, 1, &raw_idx, &raw_sc, NULL) == 0, "unaligned control query");
        if (raw_idx == brute_idx) unaligned_hits++;
    }
    double pruned_pct = 100.0 * (double)total_pruned / (double)total_tiles;
    printf("[PASS] 2. Plato P8 Adjoint query: %d/16 exact MIP & cluster (unaligned control: %d/16), %.2f%% tiles pruned\n",
           adj_hits, unaligned_hits, pruned_pct);
    CHECK(adj_hits == 16, "adj_hits == 16");
    CHECK(unaligned_hits <= 2, "unaligned control <= 2");
    CHECK(pruned_pct > 90.0, "pruned_pct > 90");

    /* 3. J-55 Certified Pruned Dinkelbach Ratio Top-1 */
    float q_on[PLATO_DIM], q_off[PLATO_DIM];
    for (int d = 0; d < PLATO_DIM; d++) { q_on[d] = 0.5f * nrand(); q_off[d] = 0.5f * nrand(); }
    double min_off = 1e300;
    for (size_t i = 0; i < N; i++) {
        double v = plato_dot64(q_off, traces + i * PLATO_DIM);
        if (v < min_off) min_off = v;
    }
    double c0 = -min_off + 1.0;
    double brute_lam = -1e300;
    size_t brute_idx = 0;
    for (size_t i = 0; i < N; i++) {
        double lv = plato_dot64(q_on, traces + i * PLATO_DIM) /
                    (plato_dot64(q_off, traces + i * PLATO_DIM) + c0);
        if (lv > brute_lam) { brute_lam = lv; brute_idx = i; }
    }
    size_t dink_idx = 0;
    double dink_lam = 0.0;
    int iters = 0;
    PlatoStats dst = {0, 0, 0, 0};
    CHECK(plato_db_query_dinkelbach(&db, q_on, q_off, c0, &dink_idx, &dink_lam, &iters, &dst) == 0, "dinkelbach");
    double dink_pruned = 100.0 * (double)dst.tiles_pruned / (double)dst.tiles_total;
    printf("[PASS] 3. J-55 Dinkelbach: lam=%.9f (diff=%.2e), idx=%zu (== %zu), iters=%d, %.2f%% pruned\n",
           dink_lam, fabs(dink_lam - brute_lam), dink_idx, brute_idx, iters, dink_pruned);
    CHECK(dink_idx == brute_idx, "dinkelbach idx match");
    CHECK(fabs(dink_lam - brute_lam) < 1e-6, "dinkelbach lambda match");
    CHECK(iters <= 8, "dinkelbach iters <= 8");
    CHECK(dink_pruned > 75.0, "dinkelbach pruned > 75");
    /* Negative control: non-positive denominator must be rejected with -2 */
    CHECK(plato_db_query_dinkelbach(&db, q_on, q_off, -min_off - 5.0, &dink_idx, &dink_lam, &iters, &dst) == -2,
          "dinkelbach negative denom rejected");

    /* 4. J-56 Dream-Logic Rank-1 Exclusion */
    const size_t N_NORMAL = 400, N_TRAP = 1024, N_D = N_NORMAL + N_TRAP;
    float *dt = (float *)malloc(N_D * PLATO_DIM * sizeof(float));
    CHECK(dt != NULL, "malloc dt");
    float u_true[PLATO_DIM];
    double un2 = 0.0;
    for (int d = 0; d < PLATO_DIM; d++) { u_true[d] = nrand(); un2 += (double)u_true[d] * (double)u_true[d]; }
    float uinv = 1.0f / (float)sqrt(un2);
    for (int d = 0; d < PLATO_DIM; d++) u_true[d] *= uinv;

    for (size_t i = 0; i < N_NORMAL; i++) {
        double n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; d++) { dt[i * PLATO_DIM + d] = nrand(); n2 += (double)dt[i * PLATO_DIM + d] * (double)dt[i * PLATO_DIM + d]; }
        float inv = 1.0f / (float)sqrt(n2);
        for (int d = 0; d < PLATO_DIM; d++) dt[i * PLATO_DIM + d] *= inv;
        /* Orthogonalize normal keys mildly against u_true to mirror J-56 setup */
        double p = plato_dot64(dt + i * PLATO_DIM, u_true);
        for (int d = 0; d < PLATO_DIM; d++) dt[i * PLATO_DIM + d] -= (float)p * u_true[d];
    }
    for (size_t i = 0; i < N_TRAP; i++) {
        for (int d = 0; d < PLATO_DIM; d++) {
            dt[(N_NORMAL + i) * PLATO_DIM + d] = 25.0f * u_true[d] + 0.2f * nrand();
        }
    }
    PlatoDB ddb;
    CHECK(plato_db_build(dt, N_D, 1, &ddb) == 0, "build dream db");
    int trapped_before = 0, recovered_after = 0;
    double min_u_cos = 1.0;
    for (int qi = 0; qi < 8; qi++) {
        size_t tgt = (size_t)(qi * 37 + 5);
        float q[PLATO_DIM];
        for (int d = 0; d < PLATO_DIM; d++) {
            q[d] = 0.8f * dt[tgt * PLATO_DIM + d] + 2.0f * u_true[d] + 0.02f * nrand();
        }
        size_t r_idx = 0; float r_sc = 0.0f;
        CHECK(plato_db_query_topk(&ddb, q, 1, &r_idx, &r_sc, NULL) == 0, "dream baseline query");
        if (r_idx >= N_NORMAL) trapped_before++;

        float u_hat[PLATO_DIM];
        CHECK(plato_db_query_dream_exclude(&ddb, q, 8, 1, &r_idx, &r_sc, u_hat, NULL) == 0, "dream exclude");
        if (r_idx == tgt) recovered_after++;
        double ucos = fabs(plato_dot64(u_hat, u_true));
        if (ucos < min_u_cos) min_u_cos = ucos;
    }
    printf("[PASS] 4. J-56 Dream-Logic: trapped=%d/8 -> recovered=%d/8, min |u_hat.u|=%.6f (0 key rebuilds)\n",
           trapped_before, recovered_after, min_u_cos);
    CHECK(trapped_before == 8, "trapped_before == 8");
    CHECK(recovered_after == 8, "recovered_after == 8");
    CHECK(min_u_cos > 0.999, "min_u_cos > 0.999");
    plato_db_free(&ddb);

    /* 5. Plato P8 Higham polar Procrustes fit (reentrant C99) + held-out adjoint query */
    const size_t N_ANCH = 256;
    const float TRUE_SCALE = 1.85f;
    float *anch_tgt = (float *)malloc(N_ANCH * PLATO_DIM * sizeof(float));
    float *anch_src = (float *)malloc(N_ANCH * PLATO_DIM * sizeof(float));
    CHECK(anch_tgt && anch_src, "malloc anchors");
    for (size_t a = 0; a < N_ANCH; a++) {
        for (int j = 0; j < PLATO_DIM; j++) {
            anch_tgt[a * PLATO_DIM + j] = nrand();
        }
        for (int i = 0; i < PLATO_DIM; i++) {
            double acc = 0.0;
            for (int j = 0; j < PLATO_DIM; j++) {
                acc += (double)anch_tgt[a * PLATO_DIM + j] * (double)R[j * PLATO_DIM + i];
            }
            anch_src[a * PLATO_DIM + i] = (float)((double)TRUE_SCALE * acc);
        }
    }
    float R_fit[PLATO_DIM * PLATO_DIM];
    float s_fit = 0.0f;
    double orth_err = 1.0;
    CHECK(plato_procrustes_fit(anch_tgt, anch_src, N_ANCH, R_fit, &s_fit, &orth_err) == 0, "procrustes fit");
    double r_diff2 = 0.0;
    for (int k = 0; k < PLATO_DIM * PLATO_DIM; k++) {
        double d = (double)R_fit[k] - (double)R[k];
        r_diff2 += d * d;
    }
    double r_diff = sqrt(r_diff2);

    int fit_adj_hits = 0;
    for (int qi = 0; qi < 16; qi++) {
        size_t target = (size_t)((qi * 811 + 29) % N);
        const float *k_tgt = traces + target * PLATO_DIM;
        float q_src[PLATO_DIM];
        for (int i = 0; i < PLATO_DIM; i++) {
            double acc = 0.0;
            for (int j = 0; j < PLATO_DIM; j++) {
                acc += (double)TRUE_SCALE * (double)k_tgt[j] * (double)R[j * PLATO_DIM + i];
            }
            q_src[i] = (float)acc;
        }
        size_t brute_i = 0;
        float brute_s = -1e30f;
        for (size_t i = 0; i < N; i++) {
            float sc = (float)plato_dot64(k_tgt, traces + i * PLATO_DIM);
            if (sc > brute_s) { brute_s = sc; brute_i = i; }
        }
        size_t top_idx = 0;
        float top_sc = 0.0f;
        CHECK(plato_db_query_adjoint(&db, q_src, R_fit, s_fit, 1, &top_idx, &top_sc, NULL) == 0,
              "fitted adjoint query");
        if (top_idx == brute_i && (top_idx / PLATO_TILE) == (target / PLATO_TILE)) fit_adj_hits++;
    }
    CHECK(orth_err < 1e-11, "procrustes orth_err < 1e-11");
    CHECK(fabs((double)s_fit - (double)TRUE_SCALE) < 1e-4, "procrustes scale recovery");
    CHECK(r_diff < 1e-4, "procrustes R recovery");
    CHECK(fit_adj_hits == 16, "fitted adjoint 16/16");

    /* Invalid / degenerate input guards */
    CHECK(plato_procrustes_fit(anch_tgt, anch_src, PLATO_DIM - 1, R_fit, &s_fit, &orth_err) == -1,
          "procrustes rejects n_anchors < PLATO_DIM");
    CHECK(plato_procrustes_fit(NULL, anch_src, N_ANCH, R_fit, &s_fit, &orth_err) == -1,
          "procrustes rejects NULL");
    float *zeros = (float *)calloc(N_ANCH * PLATO_DIM, sizeof(float));
    CHECK(zeros != NULL, "calloc zeros");
    CHECK(plato_procrustes_fit(zeros, anch_src, N_ANCH, R_fit, &s_fit, &orth_err) == -2,
          "procrustes rejects zero matrix");
    free(zeros);
    free(anch_tgt);
    free(anch_src);
    printf("[PASS] 5. Plato P8 Procrustes fit (Higham polar): s=%.5f, orth_err=%.2e, ||dR||_F=%.2e, adj=%d/16\n",
           s_fit, orth_err, r_diff, fit_adj_hits);

    /* 6. Plato P8 boilerplate-strip mean pooling (anti-tail_k dilution guard) */
    const size_t SEQ_LEN = 12, SUF_LEN = 4;
    float seq_a[SEQ_LEN * PLATO_DIM], seq_b[SEQ_LEN * PLATO_DIM], seq_a_para[SEQ_LEN * PLATO_DIM];
    float stem_a[PLATO_DIM], stem_b[PLATO_DIM], boilerplate[PLATO_DIM];
    for (int d = 0; d < PLATO_DIM; d++) {
        stem_a[d] = (d < PLATO_DIM / 2) ? (1.0f + 0.1f * nrand()) : 0.0f;
        stem_b[d] = (d >= PLATO_DIM / 2) ? (1.0f + 0.1f * nrand()) : 0.0f;
        boilerplate[d] = 10.0f * (0.5f + 0.5f * ((d & 1) ? 1.0f : -1.0f));
    }
    for (size_t t = 0; t < SEQ_LEN; t++) {
        for (int d = 0; d < PLATO_DIM; d++) {
            if (t < SEQ_LEN - SUF_LEN) {
                seq_a[t * PLATO_DIM + d] = stem_a[d] + 0.02f * nrand();
                seq_b[t * PLATO_DIM + d] = stem_b[d] + 0.02f * nrand();
                seq_a_para[t * PLATO_DIM + d] = stem_a[d] + 0.03f * nrand();
            } else {
                seq_a[t * PLATO_DIM + d] = boilerplate[d];
                seq_b[t * PLATO_DIM + d] = boilerplate[d];
                seq_a_para[t * PLATO_DIM + d] = boilerplate[d];
            }
        }
    }
    float tail_a[PLATO_DIM], tail_b[PLATO_DIM], clean_a[PLATO_DIM], clean_b[PLATO_DIM], clean_p[PLATO_DIM];
    /* Raw tail_k=4 mean (starts at SEQ_LEN - SUF_LEN) */
    CHECK(plato_strip_boilerplate_mean_pool(seq_a + (SEQ_LEN - SUF_LEN) * PLATO_DIM, SUF_LEN, PLATO_DIM, 0, tail_a) == 0,
          "tail_a pool");
    CHECK(plato_strip_boilerplate_mean_pool(seq_b + (SEQ_LEN - SUF_LEN) * PLATO_DIM, SUF_LEN, PLATO_DIM, 0, tail_b) == 0,
          "tail_b pool");
    double trap_cos = cosine64(tail_a, tail_b);

    CHECK(plato_strip_boilerplate_mean_pool(seq_a, SEQ_LEN, PLATO_DIM, SUF_LEN, clean_a) == 0, "clean_a");
    CHECK(plato_strip_boilerplate_mean_pool(seq_b, SEQ_LEN, PLATO_DIM, SUF_LEN, clean_b) == 0, "clean_b");
    CHECK(plato_strip_boilerplate_mean_pool(seq_a_para, SEQ_LEN, PLATO_DIM, SUF_LEN, clean_p) == 0, "clean_p");
    double clean_unrel_cos = cosine64(clean_a, clean_b);
    double clean_para_cos = cosine64(clean_a, clean_p);
    CHECK(trap_cos > 0.99, "boilerplate trap reproduced");
    CHECK(fabs(clean_unrel_cos) < 0.05, "stripped unrelated cos near 0");
    CHECK(clean_para_cos > 0.99, "stripped paraphrase cos > 0.99");
    CHECK(plato_strip_boilerplate_mean_pool(seq_a, SEQ_LEN, PLATO_DIM, SEQ_LEN, clean_a) == -1,
          "reject full-length boilerplate strip");
    CHECK(plato_strip_boilerplate_mean_pool(seq_a, SEQ_LEN, PLATO_DIM, SEQ_LEN + 1, clean_a) == -1,
          "reject oversized boilerplate strip");
    printf("[PASS] 6. P8 boilerplate-strip: tail_trap_cos=%.4f -> clean_unrel=%.4f, para=%.4f\n",
           trap_cos, clean_unrel_cos, clean_para_cos);

    plato_db_free(&db);
    free(traces);
    printf("S8 PLATO-DB: ALL CHECKS PASS\n");
    return 0;
}
