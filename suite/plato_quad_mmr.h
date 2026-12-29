/*
 * suite/plato_quad_mmr.h — General-Rank Quadratic Dinkelbach (DISK_SVD) & Exact MMR
 *
 * Strictly portable C99 header-only library (-Wall -Wextra -Werror -lm).
 * Solves EXACTLY (zero false negatives, zero index rebuild):
 *   argmax_{t in [0, n)} (<q_num, k_t> + c_num) / (sum_m ||M_m k_t||_2^2 + c_den)
 * with c_den > 0 and arbitrary runtime numerator/penalty terms.
 *
 * Supports:
 *   1. Standalone arbitrary-dimension PlatoQuadIndex (SEP_BALL, DISK_SVD, COMBINED)
 *   2. Exact k-step MMR diversity reranking on the SAME index (0 rebuilds)
 *   3. Zero-rebuild adapter directly over an existing 64-D PlatoDB
 */
#ifndef XENO_PLATO_QUAD_MMR_H
#define XENO_PLATO_QUAD_MMR_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "plato_db.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PLATO_QUAD_LB_SEP_BALL = 0,
    PLATO_QUAD_LB_DISK_SVD = 1,
    PLATO_QUAD_LB_COMBINED = 2
} PlatoQuadLbMode;

typedef struct {
    int n_rows;
    const float *rows; /* [n_rows * dim], row-major */
} PlatoQuadTerm;

typedef struct {
    int n;
    int dim;
    int block_sz;
    int n_blocks;
    float *keys;     /* [n * dim], owned copy */
    float *blk_L;    /* [n_blocks * dim] */
    float *blk_U;    /* [n_blocks * dim] */
    float *blk_mu;   /* [n_blocks * dim] */
    double *blk_R;   /* [n_blocks], outward-rounded max ||k - mu||_2 */
} PlatoQuadIndex;

typedef struct {
    int best_idx;
    double best_ratio;
    double best_num;
    double best_den;
    int iters;
    uint64_t blocks_opened;
    uint64_t blocks_total;
} PlatoQuadResult;

typedef struct {
    int blk;
    double ub;
} PlatoQuadOrd;

static inline int plato_quad_cmp_desc(const void *pa, const void *pb) {
    double a = ((const PlatoQuadOrd *)pa)->ub;
    double b = ((const PlatoQuadOrd *)pb)->ub;
    if (a > b) return -1;
    if (a < b) return 1;
    int ia = ((const PlatoQuadOrd *)pa)->blk;
    int ib = ((const PlatoQuadOrd *)pb)->blk;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

static inline double plato_up_signsafe(double x, double eta_rel, double delta_abs) {
    return x + eta_rel * fabs(x) + delta_abs;
}

static inline double plato_down_signsafe(double x, double eta_rel, double delta_abs) {
    return x - eta_rel * fabs(x) - delta_abs;
}

static inline double plato_box_dot_ub(
    const float *q, const float *L, const float *U, int dim
) {
    double ub = 0.0;
    for (int d = 0; d < dim; d++) {
        double a = (double)q[d] * (double)L[d];
        double b = (double)q[d] * (double)U[d];
        ub += (a > b) ? a : b;
    }
    return ub;
}

static inline double plato_box_abs_lb(
    const float *q, const float *L, const float *U, int dim
) {
    double lo = 0.0, hi = 0.0;
    for (int d = 0; d < dim; d++) {
        double a = (double)q[d] * (double)L[d];
        double b = (double)q[d] * (double)U[d];
        lo += (a < b) ? a : b;
        hi += (a > b) ? a : b;
    }
    if (lo > 0.0) return lo;
    if (hi < 0.0) return -hi;
    return 0.0;
}

static inline double plato_mat2_sigma_max(const float *qr, const float *qi, int dim) {
    double a = 0.0, b = 0.0, d = 0.0;
    for (int i = 0; i < dim; i++) {
        double r = (double)qr[i];
        double im = qi ? (double)qi[i] : 0.0;
        a += r * r;
        b += r * im;
        d += im * im;
    }
    double diff = a - d;
    double lam = 0.5 * (a + d + sqrt(diff * diff + 4.0 * b * b));
    return (lam > 0.0) ? sqrt(lam) : 0.0;
}

/* Exact symmetric Jacobi eigenvalue solver on r x r Gram matrix G = M M^T (r <= 32).
 * Uses safe Frobenius upper bound fallback for r > 32. */
static inline double plato_matr_sigma_max(const float *M_rows, int r, int dim) {
    if (!M_rows || r <= 0 || dim <= 0) return 0.0;
    if (r == 1) {
        double s = 0.0;
        for (int d = 0; d < dim; d++) s += (double)M_rows[d] * (double)M_rows[d];
        return (s > 0.0) ? plato_up_signsafe(sqrt(s), 1e-12, 1e-14) : 0.0;
    }
    if (r == 2) {
        double s = plato_mat2_sigma_max(M_rows, M_rows + dim, dim);
        return (s > 0.0) ? plato_up_signsafe(s, 1e-12, 1e-14) : 0.0;
    }
    if (r > 32) {
        double fn2 = 0.0;
        size_t total = (size_t)r * (size_t)dim;
        for (size_t i = 0; i < total; i++) fn2 += (double)M_rows[i] * (double)M_rows[i];
        return (fn2 > 0.0) ? plato_up_signsafe(sqrt(fn2), 1e-12, 1e-14) : 0.0;
    }

    double G[32 * 32];
    for (int i = 0; i < r; i++) {
        for (int j = i; j < r; j++) {
            double s = 0.0;
            const float *ri = M_rows + (size_t)i * (size_t)dim;
            const float *rj = M_rows + (size_t)j * (size_t)dim;
            for (int d = 0; d < dim; d++) s += (double)ri[d] * (double)rj[d];
            G[i * r + j] = s;
            G[j * r + i] = s;
        }
    }
    for (int sweep = 0; sweep < 50; sweep++) {
        double max_off = 0.0;
        int p = 0, q = 1;
        for (int i = 0; i < r; i++) {
            for (int j = i + 1; j < r; j++) {
                double a = fabs(G[i * r + j]);
                if (a > max_off) {
                    max_off = a;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-14) break;
        double app = G[p * r + p], aqq = G[q * r + q], apq = G[p * r + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
        for (int k = 0; k < r; k++) {
            if (k == p || k == q) continue;
            double gkp = G[k * r + p], gkq = G[k * r + q];
            G[k * r + p] = G[p * r + k] = c * gkp - s * gkq;
            G[k * r + q] = G[q * r + k] = s * gkp + c * gkq;
        }
        G[p * r + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        G[q * r + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        G[p * r + q] = G[q * r + p] = 0.0;
    }
    double max_ev = 0.0;
    for (int i = 0; i < r; i++) {
        if (G[i * r + i] > max_ev) max_ev = G[i * r + i];
    }
    return (max_ev > 0.0) ? plato_up_signsafe(sqrt(max_ev), 1e-12, 1e-14) : 0.0;
}

static inline void plato_quad_index_free(PlatoQuadIndex *idx) {
    if (!idx) return;
    free(idx->keys);
    free(idx->blk_L);
    free(idx->blk_U);
    free(idx->blk_mu);
    free(idx->blk_R);
    memset(idx, 0, sizeof(*idx));
}

static inline int plato_quad_index_build(
    PlatoQuadIndex *idx, const float *keys, int n, int dim, int block_sz
) {
    if (!idx || !keys || n <= 0 || dim <= 0 || block_sz <= 0) return -1;
    memset(idx, 0, sizeof(*idx));
    int nb = (n + block_sz - 1) / block_sz;
    idx->n = n;
    idx->dim = dim;
    idx->block_sz = block_sz;
    idx->n_blocks = nb;
    idx->keys   = (float *)malloc((size_t)n * (size_t)dim * sizeof(float));
    idx->blk_L  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_U  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_mu = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_R  = (double *)malloc((size_t)nb * sizeof(double));
    if (!idx->keys || !idx->blk_L || !idx->blk_U || !idx->blk_mu || !idx->blk_R) {
        plato_quad_index_free(idx);
        return -1;
    }
    memcpy(idx->keys, keys, (size_t)n * (size_t)dim * sizeof(float));
    for (int b = 0; b < nb; b++) {
        int t0 = b * block_sz;
        int t1 = t0 + block_sz;
        if (t1 > n) t1 = n;
        float *L = idx->blk_L + (size_t)b * (size_t)dim;
        float *U = idx->blk_U + (size_t)b * (size_t)dim;
        float *mu = idx->blk_mu + (size_t)b * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            L[d] = keys[(size_t)t0 * (size_t)dim + (size_t)d];
            U[d] = L[d];
            mu[d] = 0.0f;
        }
        for (int t = t0; t < t1; t++) {
            const float *k = keys + (size_t)t * (size_t)dim;
            for (int d = 0; d < dim; d++) {
                if (k[d] < L[d]) L[d] = k[d];
                if (k[d] > U[d]) U[d] = k[d];
                mu[d] += k[d];
            }
        }
        float inv = 1.0f / (float)(t1 - t0);
        for (int d = 0; d < dim; d++) mu[d] *= inv;
        double mr2 = 0.0;
        for (int t = t0; t < t1; t++) {
            const float *k = keys + (size_t)t * (size_t)dim;
            double r2 = 0.0;
            for (int d = 0; d < dim; d++) {
                double df = (double)k[d] - (double)mu[d];
                r2 += df * df;
            }
            if (r2 > mr2) mr2 = r2;
        }
        idx->blk_R[b] = plato_up_signsafe(sqrt(mr2), 1e-6, 1e-12);
    }
    return 0;
}

static inline double plato_quad_block_penalty_lb_raw(
    const float *L, const float *U, const float *mu, double R, int dim,
    int n_terms, const PlatoQuadTerm *terms,
    const double *row_norms, const double *smax,
    PlatoQuadLbMode mode
) {
    double pen_lb = 0.0;
    size_t r_off = 0;
    for (int m = 0; m < n_terms; m++) {
        int nr = terms[m].n_rows;
        const float *M = terms[m].rows;
        double lb_m = 0.0;
        if (nr > 0 && M) {
            if (mode == PLATO_QUAD_LB_SEP_BALL) {
                for (int j = 0; j < nr; j++) {
                    const float *row = M + (size_t)j * (size_t)dim;
                    double dot = 0.0;
                    for (int d = 0; d < dim; d++) dot += (double)row[d] * (double)mu[d];
                    double l = fabs(dot) - row_norms[r_off + (size_t)j] * R;
                    if (l > 0.0) lb_m += l * l;
                }
            } else {
                double nm2 = 0.0;
                for (int j = 0; j < nr; j++) {
                    const float *row = M + (size_t)j * (size_t)dim;
                    double dot = 0.0;
                    for (int d = 0; d < dim; d++) dot += (double)row[d] * (double)mu[d];
                    nm2 += dot * dot;
                }
                double ld = sqrt(nm2) - smax[m] * R;
                lb_m = (ld > 0.0) ? (ld * ld) : 0.0;
                if (mode == PLATO_QUAD_LB_COMBINED) {
                    double bx2 = 0.0;
                    for (int j = 0; j < nr; j++) {
                        double b = plato_box_abs_lb(M + (size_t)j * (size_t)dim, L, U, dim);
                        bx2 += b * b;
                    }
                    if (bx2 > lb_m) lb_m = bx2;
                }
            }
            r_off += (size_t)nr;
        }
        if (lb_m > 0.0) {
            double g = plato_down_signsafe(lb_m, 1e-11, 0.0);
            if (g > 0.0) pen_lb += g;
        }
    }
    return pen_lb;
}

static inline int plato_quad_dinkelbach_raw(
    const float *keys, int n, int dim, int nb,
    const float *const *blk_L_arr,
    const float *const *blk_U_arr,
    const float *const *blk_mu_arr,
    const double *blk_R_arr,
    const size_t *blk_start_arr,
    const size_t *blk_end_arr,
    const float *q_num, double c_num,
    int n_terms, const PlatoQuadTerm *terms,
    double c_den,
    PlatoQuadLbMode mode,
    int max_iters,
    const unsigned char *excluded,
    PlatoQuadResult *out_res
) {
    if (!keys || !q_num || !out_res || n <= 0 || dim <= 0 || nb <= 0 ||
        n_terms < 0 || max_iters <= 0) {
        return -1;
    }
    if (n_terms > 0 && !terms) return -1;
    if (c_den <= 0.0) return -2;
    for (int m = 0; m < n_terms; m++) {
        if (terms[m].n_rows < 0 || (terms[m].n_rows > 0 && !terms[m].rows)) return -1;
    }

    memset(out_res, 0, sizeof(*out_res));

    size_t total_rows = 0;
    for (int m = 0; m < n_terms; m++) total_rows += (size_t)terms[m].n_rows;
    double *row_norms = total_rows ? (double *)calloc(total_rows, sizeof(double)) : NULL;
    double *smax = n_terms ? (double *)calloc((size_t)n_terms, sizeof(double)) : NULL;
    double *ubA = (double *)malloc((size_t)nb * sizeof(double));
    double *penLB = (double *)malloc((size_t)nb * sizeof(double));
    PlatoQuadOrd *ord = (PlatoQuadOrd *)malloc((size_t)nb * sizeof(PlatoQuadOrd));
    if ((total_rows && !row_norms) || (n_terms && !smax) || !ubA || !penLB || !ord) {
        free(row_norms);
        free(smax);
        free(ubA);
        free(penLB);
        free(ord);
        return -1;
    }

    size_t ro = 0;
    for (int m = 0; m < n_terms; m++) {
        for (int j = 0; j < terms[m].n_rows; j++) {
            const float *rw = terms[m].rows + (size_t)j * (size_t)dim;
            double s2 = 0.0;
            for (int d = 0; d < dim; d++) s2 += (double)rw[d] * (double)rw[d];
            row_norms[ro++] = sqrt(s2);
        }
        smax[m] = (terms[m].n_rows > 0)
            ? plato_matr_sigma_max(terms[m].rows, terms[m].n_rows, dim)
            : 0.0;
    }

    double normA = 0.0;
    for (int d = 0; d < dim; d++) normA += (double)q_num[d] * (double)q_num[d];
    normA = sqrt(normA);

    int warm_b = -1;
    double best_dm = -DBL_MAX;
    for (int b = 0; b < nb; b++) {
        const float *L = blk_L_arr[b];
        const float *U = blk_U_arr[b];
        const float *mu = blk_mu_arr[b];
        double R = blk_R_arr[b];
        double dm = 0.0;
        for (int d = 0; d < dim; d++) dm += (double)q_num[d] * (double)mu[d];
        int has_valid = 0;
        if (!excluded) {
            has_valid = (blk_start_arr[b] < blk_end_arr[b]);
        } else {
            for (size_t t = blk_start_arr[b]; t < blk_end_arr[b]; t++) {
                if (!excluded[t]) { has_valid = 1; break; }
            }
        }
        if (has_valid && dm > best_dm) {
            best_dm = dm;
            warm_b = b;
        }
        double ub_ball = dm + normA * R;
        double ub_box = plato_box_dot_ub(q_num, L, U, dim);
        double u = (ub_box < ub_ball) ? ub_box : ub_ball;
        ubA[b] = plato_up_signsafe(u, 1e-11, 1e-12) + c_num;
        penLB[b] = plato_quad_block_penalty_lb_raw(
            L, U, mu, R, dim, n_terms, terms, row_norms, smax, mode) + c_den;
    }

    if (warm_b < 0) {
        free(row_norms); free(smax); free(ubA); free(penLB); free(ord);
        return -1;
    }

    size_t t_init = blk_start_arr[warm_b];
    if (excluded) {
        for (size_t t = blk_start_arr[warm_b]; t < blk_end_arr[warm_b]; t++) {
            if (!excluded[t]) { t_init = t; break; }
        }
    }
    const float *k0 = keys + t_init * (size_t)dim;
    double num0 = c_num, den0 = c_den;
    for (int d = 0; d < dim; d++) num0 += (double)q_num[d] * (double)k0[d];
    for (int m = 0; m < n_terms; m++) {
        for (int j = 0; j < terms[m].n_rows; j++) {
            const float *rw = terms[m].rows + (size_t)j * (size_t)dim;
            double dot = 0.0;
            for (int d = 0; d < dim; d++) dot += (double)rw[d] * (double)k0[d];
            den0 += dot * dot;
        }
    }
    double lam = num0 / den0;
    int best_idx = (int)t_init;
    double best_num = num0, best_den = den0;
    uint64_t opened = 0;
    int it = 0;

    for (it = 0; it < max_iters; it++) {
        for (int b = 0; b < nb; b++) {
            ord[b].blk = b;
            /* Disable pruning safely when optimal ratio lam < 0.0 */
            ord[b].ub = (lam >= 0.0) ? (ubA[b] - lam * penLB[b]) : DBL_MAX;
        }
        qsort(ord, (size_t)nb, sizeof(PlatoQuadOrd), plato_quad_cmp_desc);

        double best_sc = -DBL_MAX;
        int found_valid = 0;
        int iter_idx = best_idx;
        double iter_num = best_num, iter_den = best_den;
        for (int i = 0; i < nb; i++) {
            if (lam >= 0.0 && found_valid && ord[i].ub < best_sc) break;
            int b = ord[i].blk;
            opened++;
            size_t t0 = blk_start_arr[b];
            size_t t1 = blk_end_arr[b];
            for (size_t t = t0; t < t1; t++) {
                if (excluded && excluded[t]) continue;
                const float *k = keys + t * (size_t)dim;
                double nm = c_num;
                for (int d = 0; d < dim; d++) nm += (double)q_num[d] * (double)k[d];
                double dn = c_den;
                for (int m = 0; m < n_terms; m++) {
                    for (int j = 0; j < terms[m].n_rows; j++) {
                        const float *rw = terms[m].rows + (size_t)j * (size_t)dim;
                        double dot = 0.0;
                        for (int d = 0; d < dim; d++) dot += (double)rw[d] * (double)k[d];
                        dn += dot * dot;
                    }
                }
                double sc = nm - lam * dn;
                if (!found_valid || sc > best_sc) {
                    found_valid = 1;
                    best_sc = sc;
                    iter_idx = (int)t;
                    iter_num = nm;
                    iter_den = dn;
                }
            }
        }
        if (!found_valid) {
            free(row_norms); free(smax); free(ubA); free(penLB); free(ord);
            return -1;
        }
        double nlam = iter_num / iter_den;
        best_idx = iter_idx;
        best_num = iter_num;
        best_den = iter_den;
        if (nlam <= lam + 1e-12) {
            lam = nlam;
            it++;
            break;
        }
        lam = nlam;
    }

    out_res->best_idx = best_idx;
    out_res->best_ratio = lam;
    out_res->best_num = best_num;
    out_res->best_den = best_den;
    out_res->iters = it;
    out_res->blocks_opened = opened;
    out_res->blocks_total = (uint64_t)nb * (uint64_t)it;

    free(row_norms);
    free(smax);
    free(ubA);
    free(penLB);
    free(ord);
    return 0;
}

static inline int plato_quad_dinkelbach_ex(
    const PlatoQuadIndex *idx,
    const float *q_num, double c_num,
    int n_terms, const PlatoQuadTerm *terms,
    double c_den,
    PlatoQuadLbMode mode,
    int max_iters,
    const unsigned char *excluded,
    PlatoQuadResult *out_res
) {
    if (!idx || !idx->keys || idx->n <= 0 || idx->dim <= 0 || idx->n_blocks <= 0) return -1;
    int nb = idx->n_blocks;
    const float **L = (const float **)malloc((size_t)nb * sizeof(const float *));
    const float **U = (const float **)malloc((size_t)nb * sizeof(const float *));
    const float **mu = (const float **)malloc((size_t)nb * sizeof(const float *));
    size_t *st = (size_t *)malloc((size_t)nb * sizeof(size_t));
    size_t *en = (size_t *)malloc((size_t)nb * sizeof(size_t));
    if (!L || !U || !mu || !st || !en) {
        free((void *)L); free((void *)U); free((void *)mu); free(st); free(en);
        return -1;
    }
    for (int b = 0; b < nb; b++) {
        L[b] = idx->blk_L + (size_t)b * (size_t)idx->dim;
        U[b] = idx->blk_U + (size_t)b * (size_t)idx->dim;
        mu[b] = idx->blk_mu + (size_t)b * (size_t)idx->dim;
        size_t t0 = (size_t)b * (size_t)idx->block_sz;
        size_t t1 = t0 + (size_t)idx->block_sz;
        if (t1 > (size_t)idx->n) t1 = (size_t)idx->n;
        st[b] = t0;
        en[b] = t1;
    }
    int rc = plato_quad_dinkelbach_raw(
        idx->keys, idx->n, idx->dim, nb, L, U, mu, idx->blk_R, st, en,
        q_num, c_num, n_terms, terms, c_den, mode, max_iters, excluded, out_res);
    free((void *)L); free((void *)U); free((void *)mu); free(st); free(en);
    return rc;
}

static inline int plato_quad_dinkelbach(
    const PlatoQuadIndex *idx,
    const float *q_num, double c_num,
    int n_terms, const PlatoQuadTerm *terms,
    double c_den,
    PlatoQuadLbMode mode,
    int max_iters,
    PlatoQuadResult *out_res
) {
    return plato_quad_dinkelbach_ex(
        idx, q_num, c_num, n_terms, terms, c_den, mode, max_iters, NULL, out_res);
}

static inline int plato_quad_mmr_topk(
    const PlatoQuadIndex *idx,
    const float *q_num,
    int k,
    double c_den,
    PlatoQuadLbMode mode,
    int *out_indices,
    double *out_ratios,
    uint64_t *out_blocks_opened
) {
    if (!idx || !idx->keys || !q_num || !out_indices || k < 1 || k > idx->n) return -1;
    if (c_den <= 0.0) return -2;

    int dim = idx->dim;
    float *M_sel = (float *)malloc((size_t)k * (size_t)dim * sizeof(float));
    unsigned char *excluded = (unsigned char *)calloc((size_t)idx->n, sizeof(unsigned char));
    if (!M_sel || !excluded) {
        free(M_sel);
        free(excluded);
        return -1;
    }

    uint64_t total_opened = 0;
    for (int step = 0; step < k; step++) {
        PlatoQuadTerm rterm = { step, M_sel };
        PlatoQuadResult mr;
        int rc = plato_quad_dinkelbach_ex(
            idx, q_num, 0.0,
            step > 0 ? 1 : 0, step > 0 ? &rterm : NULL,
            c_den, mode, 24, excluded, &mr);
        if (rc != 0) {
            free(excluded);
            free(M_sel);
            return rc;
        }
        excluded[mr.best_idx] = 1u;
        out_indices[step] = mr.best_idx;
        if (out_ratios) out_ratios[step] = mr.best_ratio;
        total_opened += mr.blocks_opened;

        const float *picked = idx->keys + (size_t)mr.best_idx * (size_t)dim;
        double n2 = 0.0;
        for (int d = 0; d < dim; d++) n2 += (double)picked[d] * (double)picked[d];
        float inv = 1.0f / (float)sqrt(n2 + 1e-12);
        for (int d = 0; d < dim; d++) M_sel[(size_t)step * (size_t)dim + (size_t)d] = picked[d] * inv;
    }

    if (out_blocks_opened) *out_blocks_opened = total_opened;
    free(excluded);
    free(M_sel);
    return 0;
}

/* Zero-rebuild adapter directly over an existing 64-D PlatoDB (0 copies of traces). */
static inline int plato_db_query_quad_dinkelbach_ex(
    const PlatoDB *db,
    const float q_num[PLATO_DIM], double c_num,
    int n_terms, const PlatoQuadTerm *terms,
    double c_den,
    PlatoQuadLbMode mode,
    int max_iters,
    const unsigned char *excluded,
    PlatoQuadResult *out_res
) {
    if (!db || !db->traces || !db->tiles || db->n_traces == 0 || db->n_tiles == 0) return -1;
    int nb = (int)db->n_tiles;
    const float **L = (const float **)malloc((size_t)nb * sizeof(const float *));
    const float **U = (const float **)malloc((size_t)nb * sizeof(const float *));
    const float **mu = (const float **)malloc((size_t)nb * sizeof(const float *));
    double *R = (double *)malloc((size_t)nb * sizeof(double));
    size_t *st = (size_t *)malloc((size_t)nb * sizeof(size_t));
    size_t *en = (size_t *)malloc((size_t)nb * sizeof(size_t));
    if (!L || !U || !mu || !R || !st || !en) {
        free((void *)L); free((void *)U); free((void *)mu); free(R); free(st); free(en);
        return -1;
    }
    for (int b = 0; b < nb; b++) {
        L[b] = db->tiles[b].lo;
        U[b] = db->tiles[b].hi;
        mu[b] = db->tiles[b].center;
        R[b] = plato_up_signsafe((double)db->tiles[b].radius, 1e-6, 1e-12);
        st[b] = db->tiles[b].start;
        en[b] = db->tiles[b].end;
    }
    int rc = plato_quad_dinkelbach_raw(
        db->traces, (int)db->n_traces, PLATO_DIM, nb, L, U, mu, R, st, en,
        q_num, c_num, n_terms, terms, c_den, mode, max_iters, excluded, out_res);
    free((void *)L); free((void *)U); free((void *)mu); free(R); free(st); free(en);
    return rc;
}

static inline int plato_db_query_quad_dinkelbach(
    const PlatoDB *db,
    const float q_num[PLATO_DIM], double c_num,
    int n_terms, const PlatoQuadTerm *terms,
    double c_den,
    PlatoQuadLbMode mode,
    int max_iters,
    PlatoQuadResult *out_res
) {
    return plato_db_query_quad_dinkelbach_ex(
        db, q_num, c_num, n_terms, terms, c_den, mode, max_iters, NULL, out_res);
}

static inline int plato_db_query_mmr_topk(
    const PlatoDB *db,
    const float q_num[PLATO_DIM],
    int k,
    double c_den,
    PlatoQuadLbMode mode,
    int *out_indices,
    double *out_ratios,
    uint64_t *out_blocks_opened
) {
    if (!db || !db->traces || !q_num || !out_indices || k < 1 || (size_t)k > db->n_traces) return -1;
    if (c_den <= 0.0) return -2;

    float *M_sel = (float *)malloc((size_t)k * (size_t)PLATO_DIM * sizeof(float));
    unsigned char *excluded = (unsigned char *)calloc(db->n_traces, sizeof(unsigned char));
    if (!M_sel || !excluded) {
        free(M_sel);
        free(excluded);
        return -1;
    }

    uint64_t total_opened = 0;
    for (int step = 0; step < k; step++) {
        PlatoQuadTerm rterm = { step, M_sel };
        PlatoQuadResult mr;
        int rc = plato_db_query_quad_dinkelbach_ex(
            db, q_num, 0.0,
            step > 0 ? 1 : 0, step > 0 ? &rterm : NULL,
            c_den, mode, 24, excluded, &mr);
        if (rc != 0) {
            free(excluded);
            free(M_sel);
            return rc;
        }
        excluded[mr.best_idx] = 1u;
        out_indices[step] = mr.best_idx;
        if (out_ratios) out_ratios[step] = mr.best_ratio;
        total_opened += mr.blocks_opened;

        const float *picked = db->traces + (size_t)mr.best_idx * (size_t)PLATO_DIM;
        double n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; d++) n2 += (double)picked[d] * (double)picked[d];
        float inv = 1.0f / (float)sqrt(n2 + 1e-12);
        for (int d = 0; d < PLATO_DIM; d++) M_sel[(size_t)step * (size_t)PLATO_DIM + (size_t)d] = picked[d] * inv;
    }

    if (out_blocks_opened) *out_blocks_opened = total_opened;
    free(excluded);
    free(M_sel);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_PLATO_QUAD_MMR_H */
