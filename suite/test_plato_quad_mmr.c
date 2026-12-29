/*
 * Test suite for General-Rank Quadratic Dinkelbach (DISK_SVD) & Exact MMR Diversity:
 *   1. Rank-8 discrete Markowitz (N=16384, D=32, BS=64, R=8): DISK_SVD vs SEP_BALL vs COMBINED vs BF
 *   2. 4-step exact MMR diversity on same index (0 rebuilds) vs BF oracle & redundancy reduction
 *   3. Zero-rebuild 64-D PlatoDB adapter (rank-6 penalty + 4-step MMR, >75% pruned)
 *   4. Edge cases & error guards (c_den <= 0, negative optimal ratio, r=1/2/33, NULL args)
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "plato_quad_mmr.h"

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,      \
                    (msg), #cond);                                            \
            return 1;                                                         \
        }                                                                     \
    } while (0)

static uint64_t g_rng = 0x4D41524B4D4D5231ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rnorm(void) {
    double u1 = ru01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * ru01());
}

static void brute_quad_ex(
    const float *keys, int n, int dim,
    const float *q, double c_num,
    const float *M, int r, double c_den,
    const unsigned char *excluded,
    int *out_idx, double *out_ratio
) {
    int bi = -1;
    double br = -DBL_MAX;
    for (int t = 0; t < n; t++) {
        if (excluded && excluded[t]) continue;
        const float *k = keys + (size_t)t * (size_t)dim;
        double nm = c_num;
        for (int d = 0; d < dim; d++) nm += (double)q[d] * (double)k[d];
        double dn = c_den;
        for (int j = 0; j < r; j++) {
            const float *rw = M + (size_t)j * (size_t)dim;
            double dt = 0.0;
            for (int d = 0; d < dim; d++) dt += (double)rw[d] * (double)k[d];
            dn += dt * dt;
        }
        double ratio = nm / dn;
        if (bi < 0 || ratio > br) {
            br = ratio;
            bi = t;
        }
    }
    *out_idx = bi;
    *out_ratio = br;
}

static void brute_quad(
    const float *keys, int n, int dim,
    const float *q, double c_num,
    const float *M, int r, double c_den,
    int *out_idx, double *out_ratio
) {
    brute_quad_ex(keys, n, dim, q, c_num, M, r, c_den, NULL, out_idx, out_ratio);
}

int main(void) {
    /* 1. Rank-8 discrete Markowitz (N=16384, D=32, BS=64, R=8) */
    {
        const int N = 16384, D = 32, BS = 64, R = 8;
        float *W = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
        float *M = (float *)malloc((size_t)R * (size_t)D * sizeof(float));
        float mu[32];
        CHECK(W && M, "malloc markowitz");

        for (int b = 0; b < N / BS; b++) {
            float c[32];
            for (int d = 0; d < D; d++) c[d] = (float)(ru01() * 0.15);
            for (int j = 0; j < BS; j++) {
                float *w = W + (size_t)(b * BS + j) * (size_t)D;
                float s = 0.0f;
                for (int d = 0; d < D; d++) {
                    float v = c[d] + 0.01f * (float)fabs(rnorm());
                    w[d] = v;
                    s += v;
                }
                for (int d = 0; d < D; d++) w[d] /= s;
            }
        }
        for (int i = 0; i < R * D; i++) M[i] = (float)(rnorm() * 0.25);
        for (int d = 0; d < D; d++) mu[d] = 0.02f + 0.18f * (float)ru01();

        PlatoQuadIndex idx;
        CHECK(plato_quad_index_build(&idx, W, N, D, BS) == 0, "build quad index");
        PlatoQuadTerm term = { R, M };
        PlatoQuadResult rsep, rsvd, rcmb;
        int bf_idx = -1;
        double bf_ratio = 0.0;
        brute_quad(W, N, D, mu, -0.02, M, R, 1e-4, &bf_idx, &bf_ratio);

        CHECK(plato_quad_dinkelbach(&idx, mu, -0.02, 1, &term, 1e-4, PLATO_QUAD_LB_SEP_BALL, 24, &rsep) == 0, "SEP_BALL");
        CHECK(plato_quad_dinkelbach(&idx, mu, -0.02, 1, &term, 1e-4, PLATO_QUAD_LB_DISK_SVD, 24, &rsvd) == 0, "DISK_SVD");
        CHECK(plato_quad_dinkelbach(&idx, mu, -0.02, 1, &term, 1e-4, PLATO_QUAD_LB_COMBINED, 24, &rcmb) == 0, "COMBINED");

        CHECK(rsep.best_idx == bf_idx && fabs(rsep.best_ratio - bf_ratio) < 1e-10, "SEP_BALL exact");
        CHECK(rsvd.best_idx == bf_idx && fabs(rsvd.best_ratio - bf_ratio) < 1e-10, "DISK_SVD exact");
        CHECK(rcmb.best_idx == bf_idx && fabs(rcmb.best_ratio - bf_ratio) < 1e-10, "COMBINED exact");
        CHECK(rsvd.blocks_opened < rsep.blocks_opened, "DISK_SVD prunes tighter than SEP_BALL");
        printf("[PASS] 1. Markowitz Rank-8: idx=%d ratio=%.6f | DISK_SVD=%llu <= SEP_BALL=%llu blks (COMBINED=%llu)\n",
               bf_idx, bf_ratio,
               (unsigned long long)rsvd.blocks_opened,
               (unsigned long long)rsep.blocks_opened,
               (unsigned long long)rcmb.blocks_opened);

        /* 2. 4-step exact MMR diversity on SAME index (0 rebuilds) */
        float Q[32];
        for (int d = 0; d < D; d++) Q[d] = (float)rnorm();
        int picked[4];
        double ratios[4];
        uint64_t mmr_blks = 0;
        CHECK(plato_quad_mmr_topk(&idx, Q, 4, 0.05, PLATO_QUAD_LB_DISK_SVD, picked, ratios, &mmr_blks) == 0, "MMR-4");

        float M_sel[4 * 32];
        unsigned char *mmr_ex = (unsigned char *)calloc((size_t)N, sizeof(unsigned char));
        CHECK(mmr_ex != NULL, "calloc mmr_ex");
        double mmr_red = 0.0, rep_red = 0.0;
        for (int step = 0; step < 4; step++) {
            int bi = -1;
            double br = 0.0;
            brute_quad_ex(W, N, D, Q, 0.0, M_sel, step, 0.05, mmr_ex, &bi, &br);
            CHECK(picked[step] == bi && fabs(ratios[step] - br) < 1e-10, "MMR step matches BF oracle");
            for (int prev = 0; prev < step; prev++) {
                CHECK(picked[step] != picked[prev], "MMR picks must be pairwise distinct");
            }
            mmr_ex[picked[step]] = 1u;
            if (step > 0) {
                for (int r = 0; r < step; r++) {
                    double d1 = 0.0, d2 = 0.0;
                    for (int d = 0; d < D; d++) {
                        d1 += (double)M_sel[r * D + d] * (double)W[(size_t)picked[step] * (size_t)D + (size_t)d];
                        d2 += (double)M_sel[r * D + d] * (double)W[(size_t)picked[0] * (size_t)D + (size_t)d];
                    }
                    mmr_red += d1 * d1;
                    rep_red += d2 * d2;
                }
            }
            double n2 = 0.0;
            for (int d = 0; d < D; d++) n2 += (double)W[(size_t)picked[step] * (size_t)D + (size_t)d] * (double)W[(size_t)picked[step] * (size_t)D + (size_t)d];
            float inv = 1.0f / (float)sqrt(n2 + 1e-12);
            for (int d = 0; d < D; d++) M_sel[step * D + d] = W[(size_t)picked[step] * (size_t)D + (size_t)d] * inv;
        }
        /* Whole winning block excluded & all-keys-excluded checks */
        memset(mmr_ex, 0, (size_t)N);
        int win_blk = picked[0] / BS;
        for (int t = win_blk * BS; t < (win_blk + 1) * BS && t < N; t++) mmr_ex[t] = 1u;
        PlatoQuadResult r_excl;
        int bi_ex = -1; double br_ex = 0.0;
        brute_quad_ex(W, N, D, Q, 0.0, M, 0, 0.05, mmr_ex, &bi_ex, &br_ex);
        CHECK(plato_quad_dinkelbach_ex(&idx, Q, 0.0, 0, NULL, 0.05, PLATO_QUAD_LB_DISK_SVD, 24, mmr_ex, &r_excl) == 0, "warm block excluded ok");
        CHECK(r_excl.best_idx == bi_ex && fabs(r_excl.best_ratio - br_ex) < 1e-10, "warm block excluded exact");
        memset(mmr_ex, 1, (size_t)N);
        CHECK(plato_quad_dinkelbach_ex(&idx, Q, 0.0, 0, NULL, 0.05, PLATO_QUAD_LB_DISK_SVD, 24, mmr_ex, &r_excl) == -1, "all excluded rejected");
        free(mmr_ex);

        CHECK(mmr_red < rep_red, "MMR redundancy strictly lower than repeat top-1");
        printf("[PASS] 2. Exact MMR-4 (0 rebuild, distinct): picked=[%d,%d,%d,%d] | red=%.5f < repeat=%.5f | blks=%llu\n",
               picked[0], picked[1], picked[2], picked[3], mmr_red, rep_red, (unsigned long long)mmr_blks);

        /* 4. Edge cases & error guards */
        PlatoQuadResult rneg, r1, r2, r33;
        int bi_neg = -1; double br_neg = 0.0;
        brute_quad(W, N, D, mu, -100.0, M, R, 0.05, &bi_neg, &br_neg);
        CHECK(plato_quad_dinkelbach(&idx, mu, -100.0, 1, &term, 0.05, PLATO_QUAD_LB_DISK_SVD, 24, &rneg) == 0, "neg ratio ok");
        CHECK(rneg.best_idx == bi_neg && fabs(rneg.best_ratio - br_neg) < 1e-10, "neg ratio exact");

        /* r = 1, r = 2, r = 33 (Frobenius fallback) */
        PlatoQuadTerm t1 = { 1, M };
        PlatoQuadTerm t2 = { 2, M };
        float *M33 = (float *)malloc((size_t)33 * (size_t)D * sizeof(float));
        CHECK(M33 != NULL, "malloc M33");
        for (int i = 0; i < 33 * D; i++) M33[i] = (float)(rnorm() * 0.15);
        PlatoQuadTerm t33 = { 33, M33 };
        int bi1 = -1, bi2 = -1, bi33 = -1;
        double br1 = 0.0, br2 = 0.0, br33 = 0.0;
        brute_quad(W, N, D, mu, 0.0, M, 1, 0.02, &bi1, &br1);
        brute_quad(W, N, D, mu, 0.0, M, 2, 0.02, &bi2, &br2);
        brute_quad(W, N, D, mu, 0.0, M33, 33, 0.02, &bi33, &br33);
        CHECK(plato_quad_dinkelbach(&idx, mu, 0.0, 1, &t1, 0.02, PLATO_QUAD_LB_DISK_SVD, 24, &r1) == 0 && r1.best_idx == bi1, "r=1 exact");
        CHECK(plato_quad_dinkelbach(&idx, mu, 0.0, 1, &t2, 0.02, PLATO_QUAD_LB_DISK_SVD, 24, &r2) == 0 && r2.best_idx == bi2, "r=2 exact");
        CHECK(plato_quad_dinkelbach(&idx, mu, 0.0, 1, &t33, 0.02, PLATO_QUAD_LB_DISK_SVD, 24, &r33) == 0 && r33.best_idx == bi33, "r=33 exact");

        CHECK(plato_quad_dinkelbach(&idx, mu, 0.0, 1, &term, 0.0, PLATO_QUAD_LB_DISK_SVD, 24, &r1) == -2, "c_den=0 rejected");
        CHECK(plato_quad_dinkelbach(&idx, mu, 0.0, 1, &term, -1.0, PLATO_QUAD_LB_DISK_SVD, 24, &r1) == -2, "c_den<0 rejected");
        CHECK(plato_quad_dinkelbach(NULL, mu, 0.0, 1, &term, 0.1, PLATO_QUAD_LB_DISK_SVD, 24, &r1) == -1, "NULL idx rejected");
        CHECK(plato_quad_mmr_topk(&idx, Q, 0, 0.1, PLATO_QUAD_LB_DISK_SVD, picked, NULL, NULL) == -1, "k=0 rejected");
        CHECK(plato_quad_mmr_topk(&idx, Q, 1, 0.0, PLATO_QUAD_LB_DISK_SVD, picked, NULL, NULL) == -2, "mmr c_den=0 rejected");

        free(M33);
        plato_quad_index_free(&idx);
        free(W);
        free(M);
        printf("[PASS] 4. Edge cases: neg_ratio exact, r=1/2/33 exact, NULL/c_den/exclusion guards OK\n");
    }

    /* 3. Zero-rebuild 64-D PlatoDB adapter (N=4096, 64 clusters x 64 traces) */
    {
        const size_t N = 4096, NC = 64;
        float *traces = (float *)malloc(N * (size_t)PLATO_DIM * sizeof(float));
        float *M6 = (float *)malloc(6u * (size_t)PLATO_DIM * sizeof(float));
        CHECK(traces && M6, "malloc platodb traces");
        float centers[64][PLATO_DIM];
        for (size_t c = 0; c < NC; c++) {
            double n2 = 0.0;
            for (int d = 0; d < PLATO_DIM; d++) {
                float v = (float)rnorm();
                centers[c][d] = v;
                n2 += (double)v * (double)v;
            }
            float inv = 4.0f / (float)sqrt(n2);
            for (int d = 0; d < PLATO_DIM; d++) centers[c][d] *= inv;
        }
        for (size_t i = 0; i < N; i++) {
            size_t c = i / PLATO_TILE;
            for (int d = 0; d < PLATO_DIM; d++) {
                traces[i * PLATO_DIM + (size_t)d] = centers[c][d] + 0.06f * (float)rnorm();
            }
        }
        for (int i = 0; i < 6 * PLATO_DIM; i++) M6[i] = (float)(rnorm() * 0.2);

        PlatoDB db;
        CHECK(plato_db_build(traces, N, 1, &db) == 0, "plato_db_build");

        float Q[PLATO_DIM];
        for (int d = 0; d < PLATO_DIM; d++) Q[d] = centers[21][d] + 0.1f * (float)rnorm();

        PlatoQuadTerm t6 = { 6, M6 };
        PlatoQuadResult res;
        CHECK(plato_db_query_quad_dinkelbach(&db, Q, 0.0, 1, &t6, 0.5, PLATO_QUAD_LB_COMBINED, 24, &res) == 0, "platodb quad");
        int bf_i = -1; double bf_r = 0.0;
        brute_quad(traces, (int)N, PLATO_DIM, Q, 0.0, M6, 6, 0.5, &bf_i, &bf_r);
        double pruned_pct = 100.0 * (1.0 - (double)res.blocks_opened / (double)res.blocks_total);
        printf("      PlatoDB quad debug: idx=%d (bf=%d) ratio=%.6f iters=%d opened=%llu/%llu (%.2f%% pruned)\n",
               res.best_idx, bf_i, res.best_ratio, res.iters,
               (unsigned long long)res.blocks_opened, (unsigned long long)res.blocks_total, pruned_pct);
        CHECK(res.best_idx == bf_i && fabs(res.best_ratio - bf_r) < 1e-10, "platodb quad exact");
        CHECK(pruned_pct > 75.0, "platodb quad pruned > 75%");

        int picked[4];
        double ratios[4];
        uint64_t mmr_blks = 0;
        CHECK(plato_db_query_mmr_topk(&db, Q, 4, 0.5, PLATO_QUAD_LB_COMBINED, picked, ratios, &mmr_blks) == 0, "platodb mmr");
        float M_sel[4 * PLATO_DIM];
        unsigned char *db_ex = (unsigned char *)calloc(N, sizeof(unsigned char));
        CHECK(db_ex != NULL, "calloc db_ex");
        for (int step = 0; step < 4; step++) {
            int bi = -1; double br = 0.0;
            brute_quad_ex(traces, (int)N, PLATO_DIM, Q, 0.0, M_sel, step, 0.5, db_ex, &bi, &br);
            CHECK(picked[step] == bi && fabs(ratios[step] - br) < 1e-10, "platodb mmr exact");
            for (int prev = 0; prev < step; prev++) {
                CHECK(picked[step] != picked[prev], "platodb MMR picks must be pairwise distinct");
            }
            db_ex[picked[step]] = 1u;
            double n2 = 0.0;
            for (int d = 0; d < PLATO_DIM; d++) n2 += (double)traces[(size_t)picked[step] * PLATO_DIM + (size_t)d] * (double)traces[(size_t)picked[step] * PLATO_DIM + (size_t)d];
            float inv = 1.0f / (float)sqrt(n2 + 1e-12);
            for (int d = 0; d < PLATO_DIM; d++) M_sel[step * PLATO_DIM + d] = traces[(size_t)picked[step] * PLATO_DIM + (size_t)d] * inv;
        }
        free(db_ex);
        printf("[PASS] 3. PlatoDB 64-D zero-rebuild adapter: rank-6 exact (%.2f%% pruned), MMR-4 distinct exact=[%d,%d,%d,%d]\n",
               pruned_pct, picked[0], picked[1], picked[2], picked[3]);

        plato_db_free(&db);
        free(M6);
    }

    printf("PLATO QUAD DISK_SVD & MMR: ALL CHECKS PASS\n");
    return 0;
}
