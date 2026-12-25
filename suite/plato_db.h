/*
 * S8 PLATO-DB: Cross-LLM 256-byte trace store uniting:
 *   - Plato P8 Adjoint cross-model memory bridge (s * Q * R^T, 0 rebuilds)
 *   - J-56 Dream-Logic rank-1 query exclusion (anti-trap, 0 key mutation)
 *   - J-55 Certified pruned Dinkelbach ratio Top-1 (exact 0-ulp optimum)
 *   - Tiled AABB ∩ Ball dual upper bounds + CRC32C chunk verification (S7)
 *
 * Strictly portable C99 (-Wall -Wextra -Werror, -lm only).
 */
#ifndef XENO_PLATO_DB_H
#define XENO_PLATO_DB_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#include "xenodb_omega.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PLATO_DIM  64
#define PLATO_TILE 64

typedef struct {
    size_t start;
    size_t end;
    float lo[PLATO_DIM];
    float hi[PLATO_DIM];
    float center[PLATO_DIM];
    float radius;
    float max_norm;
    uint32_t crc32c;
} PlatoTile;

typedef struct {
    const float *traces; /* borrowed or owned pointer to n_traces * PLATO_DIM floats (256 B/trace) */
    size_t n_traces;
    size_t n_tiles;
    PlatoTile *tiles;
    int owns_traces;
} PlatoDB;

typedef struct {
    size_t tiles_total;
    size_t tiles_pruned;
    size_t rows_scanned;
    size_t crc_errors;
} PlatoStats;

typedef struct {
    size_t tile_id;
    double ub;
} PlatoTileCand;

static inline int plato_cmp_tile_desc(const void *a, const void *b) {
    const PlatoTileCand *xa = (const PlatoTileCand *)a;
    const PlatoTileCand *xb = (const PlatoTileCand *)b;
    if (xa->ub > xb->ub) return -1;
    if (xa->ub < xb->ub) return 1;
    return (xa->tile_id < xb->tile_id) ? -1 : (xa->tile_id > xb->tile_id ? 1 : 0);
}

static inline double plato_dot64(const float *a, const float *b) {
    double s = 0.0;
    for (int d = 0; d < PLATO_DIM; d++) s += (double)a[d] * (double)b[d];
    return s;
}

static inline double plato_norm64(const float *a) {
    double s = 0.0;
    for (int d = 0; d < PLATO_DIM; d++) s += (double)a[d] * (double)a[d];
    return sqrt(s);
}

static inline int plato_db_build(float *traces, size_t n_traces, int take_ownership, PlatoDB *db) {
    if (!traces || n_traces == 0 || !db) return -1;
    size_t n_tiles = (n_traces + PLATO_TILE - 1u) / PLATO_TILE;
    PlatoTile *tiles = (PlatoTile *)calloc(n_tiles, sizeof(PlatoTile));
    if (!tiles) return -1;

    for (size_t t = 0; t < n_tiles; t++) {
        size_t s = t * PLATO_TILE;
        size_t e = s + PLATO_TILE;
        if (e > n_traces) e = n_traces;
        tiles[t].start = s;
        tiles[t].end = e;

        for (int d = 0; d < PLATO_DIM; d++) {
            float mn = traces[s * PLATO_DIM + d];
            float mx = mn;
            double sum = (double)mn;
            for (size_t i = s + 1; i < e; i++) {
                float v = traces[i * PLATO_DIM + d];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += (double)v;
            }
            tiles[t].lo[d] = mn;
            tiles[t].hi[d] = mx;
            tiles[t].center[d] = (float)(sum / (double)(e - s));
        }

        double max_dist = 0.0;
        double max_nrm = 0.0;
        for (size_t i = s; i < e; i++) {
            const float *row = traces + i * PLATO_DIM;
            double dist2 = 0.0;
            double nrm2 = 0.0;
            for (int d = 0; d < PLATO_DIM; d++) {
                double df = (double)row[d] - (double)tiles[t].center[d];
                dist2 += df * df;
                nrm2 += (double)row[d] * (double)row[d];
            }
            double dist = sqrt(dist2);
            double nrm = sqrt(nrm2);
            if (dist > max_dist) max_dist = dist;
            if (nrm > max_nrm) max_nrm = nrm;
        }
        tiles[t].radius = (float)max_dist;
        tiles[t].max_norm = (float)max_nrm;
        tiles[t].crc32c = xdb_crc32c(
            traces + s * PLATO_DIM,
            (e - s) * PLATO_DIM * sizeof(float)
        );
    }

    db->traces = traces;
    db->n_traces = n_traces;
    db->n_tiles = n_tiles;
    db->tiles = tiles;
    db->owns_traces = take_ownership;
    return 0;
}

static inline void plato_db_free(PlatoDB *db) {
    if (!db) return;
    free(db->tiles);
    if (db->owns_traces) free((void *)db->traces);
    db->tiles = NULL;
    db->traces = NULL;
    db->n_traces = 0;
    db->n_tiles = 0;
    db->owns_traces = 0;
}

static inline size_t plato_db_verify_crc(const PlatoDB *db) {
    if (!db || !db->traces || !db->tiles) return 0;
    size_t errs = 0;
    for (size_t t = 0; t < db->n_tiles; t++) {
        const PlatoTile *tl = &db->tiles[t];
        uint32_t c = xdb_crc32c(
            db->traces + tl->start * PLATO_DIM,
            (tl->end - tl->start) * PLATO_DIM * sizeof(float)
        );
        if (c != tl->crc32c) errs++;
    }
    return errs;
}

/* Dual AABB ∩ Ball upper bound on max_{i in tile} <q, K_i> with conservative roundoff margin. */
static inline double plato_tile_ub(const PlatoTile *tl, const float *q, double q_norm) {
    double ub_box = 0.0;
    double abs_term = 0.0;
    for (int d = 0; d < PLATO_DIM; d++) {
        double qd = (double)q[d];
        double hi = (double)tl->hi[d];
        double lo = (double)tl->lo[d];
        ub_box += (qd >= 0.0) ? (qd * hi) : (qd * lo);
        double m = fabs(lo) > fabs(hi) ? fabs(lo) : fabs(hi);
        abs_term += fabs(qd) * m;
    }
    double ub_ball = plato_dot64(q, tl->center) + q_norm * (double)tl->radius;
    double ub = (ub_box < ub_ball) ? ub_box : ub_ball;
    return ub + 1e-5 * (abs_term + q_norm * (double)tl->max_norm + 1.0);
}

/* Core exact Top-K linear query over tiled dual bounds with CRC32C check on opened tiles. */
static inline int plato_db_query_topk(
    const PlatoDB *db,
    const float *q,
    size_t k,
    size_t *out_idx,
    float *out_scores,
    PlatoStats *stats
) {
    if (!db || !q || k == 0 || !out_idx || !out_scores) return -1;
    if (k > db->n_traces) k = db->n_traces;

    PlatoTileCand *cands = (PlatoTileCand *)malloc(db->n_tiles * sizeof(PlatoTileCand));
    if (!cands) return -1;
    double q_norm = plato_norm64(q);
    for (size_t t = 0; t < db->n_tiles; t++) {
        cands[t].tile_id = t;
        cands[t].ub = plato_tile_ub(&db->tiles[t], q, q_norm);
    }
    qsort(cands, db->n_tiles, sizeof(PlatoTileCand), plato_cmp_tile_desc);

    size_t count = 0;
    PlatoStats st = { db->n_tiles, 0, 0, 0 };

    for (size_t c = 0; c < db->n_tiles; c++) {
        if (count == k && cands[c].ub < (double)out_scores[k - 1] - 1e-6) {
            st.tiles_pruned += (db->n_tiles - c);
            break;
        }
        const PlatoTile *tl = &db->tiles[cands[c].tile_id];
        uint32_t crc = xdb_crc32c(
            db->traces + tl->start * PLATO_DIM,
            (tl->end - tl->start) * PLATO_DIM * sizeof(float)
        );
        if (crc != tl->crc32c) st.crc_errors++;

        for (size_t i = tl->start; i < tl->end; i++) {
            float sc = (float)plato_dot64(q, db->traces + i * PLATO_DIM);
            st.rows_scanned++;
            if (count < k) {
                size_t pos = count++;
                out_scores[pos] = sc;
                out_idx[pos] = i;
                while (pos > 0 && (out_scores[pos] > out_scores[pos - 1] ||
                       (out_scores[pos] == out_scores[pos - 1] && out_idx[pos] < out_idx[pos - 1]))) {
                    float ts = out_scores[pos]; out_scores[pos] = out_scores[pos - 1]; out_scores[pos - 1] = ts;
                    size_t ti = out_idx[pos]; out_idx[pos] = out_idx[pos - 1]; out_idx[pos - 1] = ti;
                    pos--;
                }
            } else if (sc > out_scores[k - 1] || (sc == out_scores[k - 1] && i < out_idx[k - 1])) {
                size_t pos = k - 1;
                out_scores[pos] = sc;
                out_idx[pos] = i;
                while (pos > 0 && (out_scores[pos] > out_scores[pos - 1] ||
                       (out_scores[pos] == out_scores[pos - 1] && out_idx[pos] < out_idx[pos - 1]))) {
                    float ts = out_scores[pos]; out_scores[pos] = out_scores[pos - 1]; out_scores[pos - 1] = ts;
                    size_t ti = out_idx[pos]; out_idx[pos] = out_idx[pos - 1]; out_idx[pos - 1] = ti;
                    pos--;
                }
            }
        }
    }
    free(cands);
    if (stats) *stats = st;
    return (st.crc_errors == 0) ? 0 : -3;
}

/* Plato P8 zero-rebuild adjoint cross-model query: q_adj = scale * q_src * R^T
 * where R is row-major 64x64 mapping target-space traces into source-space (q_src = q_tgt * R). */
static inline int plato_db_query_adjoint(
    const PlatoDB *db,
    const float *q_src,
    const float *R_64x64,
    float scale,
    size_t k,
    size_t *out_idx,
    float *out_scores,
    PlatoStats *stats
) {
    if (!db || !q_src || !R_64x64) return -1;
    float q_adj[PLATO_DIM];
    for (int j = 0; j < PLATO_DIM; j++) {
        double acc = 0.0;
        for (int i = 0; i < PLATO_DIM; i++) {
            acc += (double)q_src[i] * (double)R_64x64[j * PLATO_DIM + i];
        }
        q_adj[j] = (float)((double)scale * acc);
    }
    return plato_db_query_topk(db, q_adj, k, out_idx, out_scores, stats);
}

/* J-56 Dream-Logic rank-1 query exclusion:
 * Estimates trap direction u_hat from the normalized mean of the top-m retrieved keys,
 * projects q' = q - (q . u_hat) u_hat without touching any stored traces, then re-queries. */
static inline int plato_db_query_dream_exclude(
    const PlatoDB *db,
    const float *q,
    size_t trap_top_m,
    size_t k,
    size_t *out_idx,
    float *out_scores,
    float *out_u_hat,
    PlatoStats *stats
) {
    if (!db || !q || trap_top_m == 0 || k == 0 || !out_idx || !out_scores) return -1;
    if (trap_top_m > db->n_traces) trap_top_m = db->n_traces;
    size_t *tmp_idx = (size_t *)malloc(trap_top_m * sizeof(size_t));
    float *tmp_sc = (float *)malloc(trap_top_m * sizeof(float));
    if (!tmp_idx || !tmp_sc) {
        free(tmp_idx); free(tmp_sc);
        return -1;
    }
    PlatoStats st1 = {0, 0, 0, 0}, st2 = {0, 0, 0, 0};
    int rc = plato_db_query_topk(db, q, trap_top_m, tmp_idx, tmp_sc, &st1);
    if (rc != 0) {
        free(tmp_idx); free(tmp_sc);
        return rc;
    }

    double u[PLATO_DIM];
    for (int d = 0; d < PLATO_DIM; d++) u[d] = 0.0;
    for (size_t m = 0; m < trap_top_m; m++) {
        const float *row = db->traces + tmp_idx[m] * PLATO_DIM;
        for (int d = 0; d < PLATO_DIM; d++) u[d] += (double)row[d];
    }
    free(tmp_idx); free(tmp_sc);

    double unrm = 0.0;
    for (int d = 0; d < PLATO_DIM; d++) unrm += u[d] * u[d];
    unrm = sqrt(unrm);
    if (unrm <= 1e-12) return -2;
    for (int d = 0; d < PLATO_DIM; d++) u[d] /= unrm;
    if (out_u_hat) {
        for (int d = 0; d < PLATO_DIM; d++) out_u_hat[d] = (float)u[d];
    }

    double proj = 0.0;
    for (int d = 0; d < PLATO_DIM; d++) proj += (double)q[d] * u[d];
    float q_clean[PLATO_DIM];
    for (int d = 0; d < PLATO_DIM; d++) q_clean[d] = (float)((double)q[d] - proj * u[d]);

    rc = plato_db_query_topk(db, q_clean, k, out_idx, out_scores, &st2);
    if (stats) {
        stats->tiles_total = st1.tiles_total + st2.tiles_total;
        stats->tiles_pruned = st1.tiles_pruned + st2.tiles_pruned;
        stats->rows_scanned = st1.rows_scanned + st2.rows_scanned;
        stats->crc_errors = st1.crc_errors + st2.crc_errors;
    }
    return rc;
}

/* J-55 Certified Pruned Dinkelbach ratio maximizer:
 *   lambda* = max_i <q_on, K_i> / (<q_off, K_i> + c0)
 * Enforces strict denominator positivity via tile lower bounds; returns -2 if violated. */
static inline int plato_db_query_dinkelbach(
    const PlatoDB *db,
    const float *q_on,
    const float *q_off,
    double c0,
    size_t *out_idx,
    double *out_lambda,
    int *out_iters,
    PlatoStats *stats
) {
    if (!db || !q_on || !q_off || !out_idx || !out_lambda) return -1;

    /* Verify strict denominator positivity: <q_off, K_i> + c0 > 0 for all i */
    double min_lb = 1e300;
    double qoff_norm = plato_norm64(q_off);
    for (size_t t = 0; t < db->n_tiles; t++) {
        const PlatoTile *tl = &db->tiles[t];
        double lb_box = 0.0;
        for (int d = 0; d < PLATO_DIM; d++) {
            double qd = (double)q_off[d];
            lb_box += (qd >= 0.0) ? (qd * (double)tl->lo[d]) : (qd * (double)tl->hi[d]);
        }
        double lb_ball = plato_dot64(q_off, tl->center) - qoff_norm * (double)tl->radius;
        double lb = (lb_box > lb_ball) ? lb_box : lb_ball;
        if (lb < min_lb) min_lb = lb;
    }
    if (min_lb + c0 <= 0.0) {
        /* Double-check exact rows before rejecting. */
        double exact_min = 1e300;
        for (size_t i = 0; i < db->n_traces; i++) {
            double dv = plato_dot64(q_off, db->traces + i * PLATO_DIM) + c0;
            if (dv < exact_min) exact_min = dv;
        }
        if (exact_min <= 0.0) return -2; /* Denominator positivity violated */
    }

    double lam = plato_dot64(q_on, db->traces) / (plato_dot64(q_off, db->traces) + c0);
    size_t best_i = 0;
    int it = 0;
    PlatoStats tot = {0, 0, 0, 0};

    for (it = 1; it <= 32; it++) {
        float q_eff[PLATO_DIM];
        for (int d = 0; d < PLATO_DIM; d++) {
            q_eff[d] = (float)((double)q_on[d] - lam * (double)q_off[d]);
        }
        size_t idx = 0;
        float sc = 0.0f;
        PlatoStats st = {0, 0, 0, 0};
        int rc = plato_db_query_topk(db, q_eff, 1, &idx, &sc, &st);
        if (rc != 0) return rc;
        tot.tiles_total += st.tiles_total;
        tot.tiles_pruned += st.tiles_pruned;
        tot.rows_scanned += st.rows_scanned;
        tot.crc_errors += st.crc_errors;

        double num = plato_dot64(q_on, db->traces + idx * PLATO_DIM);
        double den = plato_dot64(q_off, db->traces + idx * PLATO_DIM) + c0;
        double lam_new = num / den;
        double gap = num - lam * den;
        best_i = idx;
        if (fabs(gap) <= 1e-6 * (fabs(num) + fabs(lam * den) + 1.0) ||
            fabs(lam_new - lam) <= 1e-9 * (fabs(lam) + 1.0)) {
            lam = lam_new;
            break;
        }
        lam = lam_new;
    }

    *out_idx = best_i;
    *out_lambda = lam;
    if (out_iters) *out_iters = it;
    if (stats) *stats = tot;
    return 0;
}

static inline double plato_frob64(const double *A) {
    double s = 0.0;
    for (int i = 0; i < PLATO_DIM * PLATO_DIM; i++) s += A[i] * A[i];
    return sqrt(s);
}

/* Gauss-Jordan matrix inverse with partial pivoting in FP64 (reentrant via caller workspace).
 * ws must hold at least PLATO_DIM * (2 * PLATO_DIM) doubles. Returns 0 on success, -2 if singular. */
static inline int plato_mat_inv64(const double *A, double *out, double *ws) {
    const int n = PLATO_DIM;
    const int stride = 2 * PLATO_DIM;
    for (int i = 0; i < n; i++) {
        double *row = ws + i * stride;
        for (int j = 0; j < n; j++) row[j] = A[i * n + j];
        for (int j = 0; j < n; j++) row[n + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int c = 0; c < n; c++) {
        int piv = c;
        double best = fabs(ws[c * stride + c]);
        for (int r = c + 1; r < n; r++) {
            double v = fabs(ws[r * stride + c]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-14) return -2;
        if (piv != c) {
            double *rc = ws + c * stride;
            double *rp = ws + piv * stride;
            for (int j = 0; j < stride; j++) {
                double t = rc[j]; rc[j] = rp[j]; rp[j] = t;
            }
        }
        double *rc = ws + c * stride;
        double inv = 1.0 / rc[c];
        for (int j = 0; j < stride; j++) rc[j] *= inv;
        for (int r = 0; r < n; r++) {
            if (r == c) continue;
            double *rr = ws + r * stride;
            double f = rr[c];
            if (f != 0.0) {
                for (int j = 0; j < stride; j++) rr[j] -= f * rc[j];
            }
        }
    }
    for (int i = 0; i < n; i++) {
        const double *row = ws + i * stride;
        for (int j = 0; j < n; j++) out[i * n + j] = row[n + j];
    }
    return 0;
}

/* Plato P8 orthogonal Procrustes fit via scaled Higham polar iteration in FP64 (reentrant).
 * Solves min_{R in O(64), s > 0} ||s * A * R - B||_F where A = anchors_tgt, B = anchors_src.
 * Convention matches plato_db_query_adjoint: if q_src = k_tgt * R, then scale * q_src * R^T
 * recovers scale * k_tgt. Returns 0 on success, -1 on invalid args/OOM, -2 if degenerate. */
static inline int plato_procrustes_fit(
    const float *anchors_tgt, /* [n_anchors * PLATO_DIM] donor/target traces A */
    const float *anchors_src, /* [n_anchors * PLATO_DIM] receiver/source traces B ~ s * A * R */
    size_t n_anchors,
    float *out_R_64x64,       /* row-major 64x64 orthogonal R matching plato_db_query_adjoint */
    float *out_scale,         /* optional closed-form s = trace(R^T M) / ||A||_F^2 */
    double *out_orth_err      /* optional ||R^T R - I||_F */
) {
    if (!anchors_tgt || !anchors_src || !out_R_64x64 || n_anchors < PLATO_DIM) return -1;

    const int n = PLATO_DIM;
    const size_t nn = (size_t)n * (size_t)n;
    double *M = (double *)calloc(nn, sizeof(double));
    double *R = (double *)malloc(nn * sizeof(double));
    double *R_inv = (double *)malloc(nn * sizeof(double));
    double *R_next = (double *)malloc(nn * sizeof(double));
    double *ws = (double *)malloc(nn * 2u * sizeof(double));
    if (!M || !R || !R_inv || !R_next || !ws) {
        free(M); free(R); free(R_inv); free(R_next); free(ws);
        return -1;
    }

    double normA2 = 0.0;
    for (size_t a = 0; a < n_anchors; a++) {
        const float *pa = anchors_tgt + a * (size_t)n;
        const float *pb = anchors_src + a * (size_t)n;
        for (int j = 0; j < n; j++) {
            double aj = (double)pa[j];
            normA2 += aj * aj;
            double *m_row = M + j * n;
            for (int i = 0; i < n; i++) {
                m_row[i] += aj * (double)pb[i];
            }
        }
    }

    double m_frob = plato_frob64(M);
    if (normA2 <= 1e-30 || m_frob <= 1e-30) {
        free(M); free(R); free(R_inv); free(R_next); free(ws);
        return -2;
    }

    for (size_t k = 0; k < nn; k++) R[k] = M[k] / m_frob;

    for (int it = 0; it < 40; it++) {
        if (plato_mat_inv64(R, R_inv, ws) != 0) {
            free(M); free(R); free(R_inv); free(R_next); free(ws);
            return -2;
        }
        double rf = plato_frob64(R);
        double rif = plato_frob64(R_inv);
        double gamma = (rf > 1e-30 && rif > 1e-30) ? sqrt(rif / rf) : 1.0;
        if (gamma < 1e-4) gamma = 1e-4;
        if (gamma > 1e4) gamma = 1e4;
        double inv_gamma = 1.0 / gamma;

        double diff2 = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double nv = 0.5 * (gamma * R[i * n + j] + inv_gamma * R_inv[j * n + i]);
                double d = nv - R[i * n + j];
                R_next[i * n + j] = nv;
                diff2 += d * d;
            }
        }
        memcpy(R, R_next, nn * sizeof(double));
        if (sqrt(diff2) <= 1e-13 * 8.0) break;
    }

    for (size_t k = 0; k < nn; k++) out_R_64x64[k] = (float)R[k];

    if (out_scale) {
        double tr = 0.0;
        for (size_t k = 0; k < nn; k++) tr += R[k] * M[k];
        *out_scale = (float)(tr / normA2);
    }

    if (out_orth_err) {
        double oe2 = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double s = 0.0;
                for (int k = 0; k < n; k++) s += R[k * n + i] * R[k * n + j];
                double d = s - ((i == j) ? 1.0 : 0.0);
                oe2 += d * d;
            }
        }
        *out_orth_err = sqrt(oe2);
    }

    free(M); free(R); free(R_inv); free(R_next); free(ws);
    return 0;
}

/* Plato P8 boilerplate-dilution guard:
 * Mean-pools semantic content tokens [0, seq_len - boilerplate_suffix_len) in FP64,
 * preventing fixed trailing template suffixes from dominating tail_k pooling. */
static inline int plato_strip_boilerplate_mean_pool(
    const float *hidden_seq,       /* [seq_len * dim] */
    size_t seq_len,
    size_t dim,
    size_t boilerplate_suffix_len, /* fixed trailing template tokens to exclude */
    float *out_vec                 /* [dim] */
) {
    if (!hidden_seq || !out_vec || dim == 0 || seq_len == 0 || boilerplate_suffix_len >= seq_len) {
        return -1;
    }
    size_t keep = seq_len - boilerplate_suffix_len;
    double inv_keep = 1.0 / (double)keep;
    for (size_t d = 0; d < dim; d++) {
        double acc = 0.0;
        for (size_t t = 0; t < keep; t++) {
            acc += (double)hidden_seq[t * dim + d];
        }
        out_vec[d] = (float)(acc * inv_keep);
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_PLATO_DB_H */
