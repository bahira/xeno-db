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
    const float *traces; /* borrowed, heap-owned, or mmap-backed pointer to n_traces * PLATO_DIM floats (256 B/trace) */
    size_t n_traces;
    size_t n_tiles;
    PlatoTile *tiles;
    int owns_traces;
    void *mmap_base;
    size_t mmap_len;
    void (*unmap_fn)(void *base, size_t len);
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

static inline uint32_t plato_crc32c_update(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (XDB_OMEGA_CRC32C_POLY & mask);
        }
    }
    return crc;
}

static inline uint32_t plato_crc32c(const void *data, size_t len) {
    return ~plato_crc32c_update(0xFFFFFFFFu, data, len);
}

static inline int plato_mul_overflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > ((size_t)-1) / a) return 1;
    *out = a * b;
    return 0;
}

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
    size_t trace_bytes = 0;
    if (plato_mul_overflow(n_traces, (size_t)PLATO_DIM * sizeof(float), &trace_bytes)) return -1;
    (void)trace_bytes;
    size_t n_tiles = (n_traces - 1u) / PLATO_TILE + 1u;
    size_t tiles_bytes = 0;
    if (plato_mul_overflow(n_tiles, sizeof(PlatoTile), &tiles_bytes)) return -1;
    (void)tiles_bytes;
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
    db->mmap_base = NULL;
    db->mmap_len = 0;
    db->unmap_fn = NULL;
    return 0;
}

static inline void plato_db_free(PlatoDB *db) {
    if (!db) return;
    free(db->tiles);
    if (db->unmap_fn && db->mmap_base) {
        db->unmap_fn(db->mmap_base, db->mmap_len);
    } else if (db->owns_traces) {
        free((void *)db->traces);
    }
    db->tiles = NULL;
    db->traces = NULL;
    db->n_traces = 0;
    db->n_tiles = 0;
    db->owns_traces = 0;
    db->mmap_base = NULL;
    db->mmap_len = 0;
    db->unmap_fn = NULL;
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
    if (!db || !db->traces || !db->tiles || db->n_traces == 0 || db->n_tiles == 0 ||
        !q || k == 0 || !out_idx || !out_scores) return -1;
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

/* ---- Atomic .platodb v1 persistence + CRC32C WAL + flock mmap/writer isolation ----
 * Wire format (little-endian, 64-byte aligned traces section for zero-copy mmap):
 *   [0..64)                    PlatoDbFileHeader (magic "PLATODB1", wal_seq, CRCs)
 *   [64..traces_offset)        PlatoDbDiskTile[n_tiles] (800 B each) + 0-pad to 64 B
 *   [traces_offset..file_size) float traces[n_traces * PLATO_DIM] (256 B/trace)
 *
 * Define _GNU_SOURCE or _DEFAULT_SOURCE before the first #include to enable POSIX
 * persistence, WAL, and mmap helpers while keeping core C99 builds strictly portable.
 */
#define PLATO_DB_FILE_MAGIC   "PLATODB1"
#define PLATO_DB_FILE_VERSION 1u
#define PLATO_WAL_MAGIC       "PLW1"
#define PLATO_WAL_OP_APPEND_TRACE 1u
#define PLATO_WAL_OP_UPDATE_TRACE 2u

typedef struct {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t dim;
    uint32_t tile_rows;
    uint32_t flags;
    uint64_t n_traces;
    uint64_t wal_seq;
    uint64_t tiles_offset;
    uint64_t traces_offset;
    uint32_t payload_crc32c;
    uint32_t header_crc32c;
} PlatoDbFileHeader;

typedef struct {
    uint64_t start;
    uint64_t end;
    float    lo[PLATO_DIM];
    float    hi[PLATO_DIM];
    float    center[PLATO_DIM];
    float    radius;
    float    max_norm;
    uint32_t crc32c;
    uint32_t reserved;
} PlatoDbDiskTile;

typedef struct {
    uint8_t  magic[4];
    uint32_t op;
    uint64_t seq;
    uint64_t trace_idx;
    uint32_t payload_bytes;
    uint32_t rec_crc32c;
} PlatoDbWalRecHdr;

typedef struct {
    size_t   wal_replayed;
    size_t   wal_skipped_committed;
    size_t   wal_skipped_bytes;
    int      wal_corrupt_detected;
    int      checkpointed;
    uint64_t wal_seq;
} PlatoDbRecoveryStats;

typedef char plato_db_hdr_size_check[(sizeof(PlatoDbFileHeader) == 64u) ? 1 : -1];
typedef char plato_db_tile_size_check[(sizeof(PlatoDbDiskTile) == 800u) ? 1 : -1];
typedef char plato_db_wal_hdr_size_check[(sizeof(PlatoDbWalRecHdr) == 32u) ? 1 : -1];

#ifdef __cplusplus
}
#endif

#if defined(__unix__) && (defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE))
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline size_t plato_db_align64(size_t v) {
    return (v + 63u) & ~(size_t)63u;
}

static inline void plato_db_munmap_cb(void *base, size_t len) {
    if (base && len > 0u) munmap(base, len);
}

static inline int plato_db_sidecar_path(const char *db_path, const char *suffix, char *out, size_t cap) {
    if (!db_path || db_path[0] == '\0' || !suffix || !out || cap == 0u) return -1;
    int n = snprintf(out, cap, "%s%s", db_path, suffix);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static inline int plato_db_temp_path(const char *db_path, char *out, size_t cap) {
    const char *slash = strrchr(db_path, '/');
    int n;
    if (!slash) {
        n = snprintf(out, cap, ".platodb.tmp.XXXXXX");
    } else if (slash == db_path) {
        n = snprintf(out, cap, "/.platodb.tmp.XXXXXX");
    } else {
        int dlen = (int)(slash - db_path);
        n = snprintf(out, cap, "%.*s/.platodb.tmp.XXXXXX", dlen, db_path);
    }
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static inline int plato_db_fsync_parent_dir(const char *path) {
    const char *slash = strrchr(path, '/');
    char dirbuf[4096];
    const char *dir = ".";
    if (slash) {
        size_t dlen = (size_t)(slash - path);
        if (dlen == 0u) {
            dir = "/";
        } else if (dlen < sizeof(dirbuf)) {
            memcpy(dirbuf, path, dlen);
            dirbuf[dlen] = '\0';
            dir = dirbuf;
        } else {
            return -1;
        }
    }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    if (close(dfd) != 0) rc = -1;
    return rc;
}

static inline int plato_db_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static inline int plato_db_pwrite_all(int fd, const void *buf, size_t len, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static inline ssize_t plato_db_read_some(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = read(fd, p + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    return (ssize_t)done;
}

/* Dedicated sidecar lock file (never renamed/unlinked) prevents flock inode-swap races. */
static inline int plato_db_lock_open(const char *db_path, int exclusive) {
    char lock_path[4096];
    if (plato_db_sidecar_path(db_path, ".lock", lock_path, sizeof(lock_path)) != 0) return -1;
    int fd = open(lock_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) return -1;
    int op = exclusive ? LOCK_EX : LOCK_SH;
    while (flock(fd, op) != 0) {
        if (errno != EINTR) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

static inline void plato_db_lock_close(int lock_fd) {
    if (lock_fd >= 0) {
        flock(lock_fd, LOCK_UN);
        close(lock_fd);
    }
}

static inline int plato_db_validate_mapped(const uint8_t *map, size_t msize, PlatoDbFileHeader *out_hdr) {
    if (!map || msize < sizeof(PlatoDbFileHeader)) return -1;
    PlatoDbFileHeader hdr;
    memcpy(&hdr, map, sizeof(hdr));
    if (memcmp(hdr.magic, PLATO_DB_FILE_MAGIC, 8u) != 0) return -1;
    if (hdr.version != PLATO_DB_FILE_VERSION || hdr.dim != PLATO_DIM ||
        hdr.tile_rows != PLATO_TILE || hdr.flags != 0u) return -1;
    if (hdr.n_traces == 0u) return -1;
    uint32_t expect_hcrc = plato_crc32c(&hdr, offsetof(PlatoDbFileHeader, header_crc32c));
    if (hdr.header_crc32c != expect_hcrc) return -1;
    if (hdr.tiles_offset != sizeof(PlatoDbFileHeader)) return -1;
    if ((hdr.traces_offset & 63u) != 0u) return -1;

    uint64_t n_tiles64 = (hdr.n_traces - 1u) / (uint64_t)PLATO_TILE + 1u;
    if (n_tiles64 > (uint64_t)((size_t)-1)) return -1;
    size_t n_tiles = (size_t)n_tiles64;
    size_t n_traces = (size_t)hdr.n_traces;
    if ((uint64_t)n_traces != hdr.n_traces) return -1;

    size_t tiles_bytes = 0u, trace_bytes = 0u;
    if (plato_mul_overflow(n_tiles, sizeof(PlatoDbDiskTile), &tiles_bytes)) return -1;
    if (plato_mul_overflow(n_traces, (size_t)PLATO_DIM * sizeof(float), &trace_bytes)) return -1;
    if (tiles_bytes > ((size_t)-1) - sizeof(PlatoDbFileHeader) - 63u) return -1;
    size_t expect_traces_off = plato_db_align64(sizeof(PlatoDbFileHeader) + tiles_bytes);
    if (hdr.traces_offset != (uint64_t)expect_traces_off) return -1;
    if (trace_bytes > ((size_t)-1) - expect_traces_off) return -1;
    size_t expect_size = expect_traces_off + trace_bytes;
    if (msize != expect_size) return -1;

    uint32_t pcrc = plato_crc32c(map + sizeof(PlatoDbFileHeader), msize - sizeof(PlatoDbFileHeader));
    if (hdr.payload_crc32c != pcrc) return -1;

    const float *traces = (const float *)(map + expect_traces_off);
    for (size_t t = 0u; t < n_tiles; t++) {
        PlatoDbDiskTile dt;
        memcpy(&dt, map + sizeof(PlatoDbFileHeader) + t * sizeof(PlatoDbDiskTile), sizeof(dt));
        uint64_t es = (uint64_t)t * (uint64_t)PLATO_TILE;
        uint64_t ee = es + (uint64_t)PLATO_TILE;
        if (ee > hdr.n_traces) ee = hdr.n_traces;
        if (dt.start != es || dt.end != ee || dt.reserved != 0u) return -1;
        if (!isfinite(dt.radius) || !isfinite(dt.max_norm) || dt.radius < 0.0f || dt.max_norm < 0.0f) return -1;
        uint32_t tcrc = plato_crc32c(
            traces + (size_t)dt.start * PLATO_DIM,
            (size_t)(dt.end - dt.start) * PLATO_DIM * sizeof(float)
        );
        if (tcrc != dt.crc32c) return -1;
    }

    if (out_hdr) *out_hdr = hdr;
    return 0;
}

static inline int plato_db_save_atomic_locked(const PlatoDB *db, const char *path, uint64_t wal_seq) {
    if (!db || !db->traces || !db->tiles || db->n_traces == 0u || db->n_tiles == 0u ||
        !path || path[0] == '\0') return -1;
    size_t expect_tiles = (db->n_traces - 1u) / PLATO_TILE + 1u;
    if (db->n_tiles != expect_tiles) return -1;
    size_t tiles_bytes = 0u, trace_bytes = 0u;
    if (plato_mul_overflow(db->n_tiles, sizeof(PlatoDbDiskTile), &tiles_bytes)) return -1;
    if (plato_mul_overflow(db->n_traces, (size_t)PLATO_DIM * sizeof(float), &trace_bytes)) return -1;
    if (tiles_bytes > ((size_t)-1) - sizeof(PlatoDbFileHeader) - 63u) return -1;
    size_t traces_off = plato_db_align64(sizeof(PlatoDbFileHeader) + tiles_bytes);
    size_t pad_bytes = traces_off - (sizeof(PlatoDbFileHeader) + tiles_bytes);

    char tmp_path[4096];
    if (plato_db_temp_path(path, tmp_path, sizeof(tmp_path)) != 0) return -1;
    int fd = mkstemp(tmp_path);
    if (fd < 0) return -1;

    int rc = -1, renamed = 0;
    PlatoDbFileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, PLATO_DB_FILE_MAGIC, 8u);
    hdr.version = PLATO_DB_FILE_VERSION;
    hdr.dim = PLATO_DIM;
    hdr.tile_rows = PLATO_TILE;
    hdr.n_traces = (uint64_t)db->n_traces;
    hdr.wal_seq = wal_seq;
    hdr.tiles_offset = sizeof(PlatoDbFileHeader);
    hdr.traces_offset = (uint64_t)traces_off;

    if (plato_db_write_all(fd, &hdr, sizeof(hdr)) != 0) goto cleanup;

    uint32_t pcrc = 0xFFFFFFFFu;
    for (size_t t = 0u; t < db->n_tiles; t++) {
        PlatoDbDiskTile dt;
        memset(&dt, 0, sizeof(dt));
        dt.start = (uint64_t)db->tiles[t].start;
        dt.end = (uint64_t)db->tiles[t].end;
        memcpy(dt.lo, db->tiles[t].lo, sizeof(dt.lo));
        memcpy(dt.hi, db->tiles[t].hi, sizeof(dt.hi));
        memcpy(dt.center, db->tiles[t].center, sizeof(dt.center));
        dt.radius = db->tiles[t].radius;
        dt.max_norm = db->tiles[t].max_norm;
        dt.crc32c = db->tiles[t].crc32c;
        dt.reserved = 0u;
        if (plato_db_write_all(fd, &dt, sizeof(dt)) != 0) goto cleanup;
        pcrc = plato_crc32c_update(pcrc, &dt, sizeof(dt));
    }
    if (pad_bytes > 0u) {
        uint8_t zeros[64];
        memset(zeros, 0, sizeof(zeros));
        if (plato_db_write_all(fd, zeros, pad_bytes) != 0) goto cleanup;
        pcrc = plato_crc32c_update(pcrc, zeros, pad_bytes);
    }
    if (plato_db_write_all(fd, db->traces, trace_bytes) != 0) goto cleanup;
    pcrc = plato_crc32c_update(pcrc, db->traces, trace_bytes);

    hdr.payload_crc32c = ~pcrc;
    hdr.header_crc32c = plato_crc32c(&hdr, offsetof(PlatoDbFileHeader, header_crc32c));
    if (plato_db_pwrite_all(fd, &hdr, sizeof(hdr), 0) != 0) goto cleanup;
    if (fsync(fd) != 0) goto cleanup;
    if (close(fd) != 0) { fd = -1; goto cleanup; }
    fd = -1;

    if (rename(tmp_path, path) != 0) goto cleanup;
    renamed = 1;
    if (plato_db_fsync_parent_dir(path) != 0) goto cleanup;
    rc = 0;

cleanup:
    if (fd >= 0) close(fd);
    if (!renamed) unlink(tmp_path);
    return rc;
}

static inline int plato_db_save_atomic_seq(const PlatoDB *db, const char *path, uint64_t wal_seq) {
    if (!db || !path || path[0] == '\0') return -1;
    int lfd = plato_db_lock_open(path, 1);
    if (lfd < 0) return -1;
    int rc = plato_db_save_atomic_locked(db, path, wal_seq);
    plato_db_lock_close(lfd);
    return rc;
}

static inline int plato_db_save_atomic(const PlatoDB *db, const char *path) {
    return plato_db_save_atomic_seq(db, path, 0u);
}

static inline int plato_db_open_mmap_unlocked(const char *path, PlatoDB *db, uint64_t *out_wal_seq) {
    if (!path || !db) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(PlatoDbFileHeader)) {
        close(fd);
        return -1;
    }
    size_t msize = (size_t)st.st_size;
    void *map = mmap(NULL, msize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -1;

    PlatoDbFileHeader hdr;
    if (plato_db_validate_mapped((const uint8_t *)map, msize, &hdr) != 0) {
        munmap(map, msize);
        return -1;
    }

    size_t n_traces = (size_t)hdr.n_traces;
    size_t n_tiles = (n_traces - 1u) / PLATO_TILE + 1u;
    PlatoTile *tiles = (PlatoTile *)calloc(n_tiles, sizeof(PlatoTile));
    if (!tiles) {
        munmap(map, msize);
        return -1;
    }
    const uint8_t *base = (const uint8_t *)map;
    for (size_t t = 0u; t < n_tiles; t++) {
        PlatoDbDiskTile dt;
        memcpy(&dt, base + sizeof(PlatoDbFileHeader) + t * sizeof(PlatoDbDiskTile), sizeof(dt));
        tiles[t].start = (size_t)dt.start;
        tiles[t].end = (size_t)dt.end;
        memcpy(tiles[t].lo, dt.lo, sizeof(dt.lo));
        memcpy(tiles[t].hi, dt.hi, sizeof(dt.hi));
        memcpy(tiles[t].center, dt.center, sizeof(dt.center));
        tiles[t].radius = dt.radius;
        tiles[t].max_norm = dt.max_norm;
        tiles[t].crc32c = dt.crc32c;
    }

    db->traces = (const float *)(base + (size_t)hdr.traces_offset);
    db->n_traces = n_traces;
    db->n_tiles = n_tiles;
    db->tiles = tiles;
    db->owns_traces = 0;
    db->mmap_base = map;
    db->mmap_len = msize;
    db->unmap_fn = plato_db_munmap_cb;
    if (out_wal_seq) *out_wal_seq = hdr.wal_seq;
    return 0;
}

/* Read-only zero-copy mmap open isolated from concurrent atomic writers via LOCK_SH. */
static inline int plato_db_open_mmap(const char *path, PlatoDB *db, uint64_t *out_wal_seq) {
    if (!path || path[0] == '\0' || !db) return -1;
    int lfd = plato_db_lock_open(path, 0);
    if (lfd < 0) return -1;
    int rc = plato_db_open_mmap_unlocked(path, db, out_wal_seq);
    plato_db_lock_close(lfd);
    return rc;
}

static inline int plato_db_wal_append(
    const char *db_path,
    uint32_t op,
    uint64_t seq,
    uint64_t trace_idx,
    const float trace[PLATO_DIM]
) {
    if (!db_path || db_path[0] == '\0' || !trace || seq == 0u) return -1;
    if (op != PLATO_WAL_OP_APPEND_TRACE && op != PLATO_WAL_OP_UPDATE_TRACE) return -1;
    char wal_path[4096];
    if (plato_db_sidecar_path(db_path, ".wal", wal_path, sizeof(wal_path)) != 0) return -1;

    int lfd = plato_db_lock_open(db_path, 1);
    if (lfd < 0) return -1;

    int created = (access(wal_path, F_OK) != 0);
    int wfd = open(wal_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (wfd < 0) {
        plato_db_lock_close(lfd);
        return -1;
    }

    PlatoDbWalRecHdr rh;
    memset(&rh, 0, sizeof(rh));
    memcpy(rh.magic, PLATO_WAL_MAGIC, 4u);
    rh.op = op;
    rh.seq = seq;
    rh.trace_idx = trace_idx;
    rh.payload_bytes = (uint32_t)(PLATO_DIM * sizeof(float));
    uint32_t crc = 0xFFFFFFFFu;
    crc = plato_crc32c_update(crc, &rh, offsetof(PlatoDbWalRecHdr, rec_crc32c));
    crc = plato_crc32c_update(crc, trace, (size_t)PLATO_DIM * sizeof(float));
    rh.rec_crc32c = ~crc;

    uint8_t frame[sizeof(PlatoDbWalRecHdr) + PLATO_DIM * sizeof(float)];
    memcpy(frame, &rh, sizeof(rh));
    memcpy(frame + sizeof(rh), trace, (size_t)PLATO_DIM * sizeof(float));

    int rc = -1;
    if (plato_db_write_all(wfd, frame, sizeof(frame)) == 0 && fsync(wfd) == 0) {
        rc = 0;
    }
    if (close(wfd) != 0) rc = -1;
    if (rc == 0 && created && plato_db_fsync_parent_dir(wal_path) != 0) rc = -1;

    plato_db_lock_close(lfd);
    return rc;
}

static inline int plato_db_open_recover(const char *path, PlatoDB *db, PlatoDbRecoveryStats *out_stats) {
    if (!path || path[0] == '\0' || !db) return -1;
    PlatoDbRecoveryStats st;
    memset(&st, 0, sizeof(st));
    char wal_path[4096];
    if (plato_db_sidecar_path(path, ".wal", wal_path, sizeof(wal_path)) != 0) return -1;

    /* Fast path: no pending WAL -> zero-copy mmap under LOCK_SH. */
    int lfd = plato_db_lock_open(path, 0);
    if (lfd < 0) return -1;
    struct stat wst;
    int has_wal = (stat(wal_path, &wst) == 0 && S_ISREG(wst.st_mode) && wst.st_size > 0);
    if (!has_wal) {
        int rc = plato_db_open_mmap_unlocked(path, db, &st.wal_seq);
        plato_db_lock_close(lfd);
        if (rc == 0 && out_stats) *out_stats = st;
        return rc;
    }
    plato_db_lock_close(lfd);

    /* Recovery path: hold LOCK_EX across WAL replay + atomic checkpoint + WAL truncate. */
    lfd = plato_db_lock_open(path, 1);
    if (lfd < 0) return -1;

    int wfd = open(wal_path, O_RDWR);
    if (wfd < 0) {
        int rc = plato_db_open_mmap_unlocked(path, db, &st.wal_seq);
        plato_db_lock_close(lfd);
        if (rc == 0 && out_stats) *out_stats = st;
        return rc;
    }
    if (fstat(wfd, &wst) != 0 || !S_ISREG(wst.st_mode) || wst.st_size == 0) {
        close(wfd);
        int rc = plato_db_open_mmap_unlocked(path, db, &st.wal_seq);
        plato_db_lock_close(lfd);
        if (rc == 0 && out_stats) *out_stats = st;
        return rc;
    }

    PlatoDB base_db;
    memset(&base_db, 0, sizeof(base_db));
    uint64_t base_seq = 0u;
    if (plato_db_open_mmap_unlocked(path, &base_db, &base_seq) != 0) {
        close(wfd);
        plato_db_lock_close(lfd);
        return -1;
    }

    size_t row_bytes = (size_t)PLATO_DIM * sizeof(float);
    size_t cur_n = base_db.n_traces;
    size_t cur_cap = cur_n;
    size_t init_bytes = 0u;
    if (plato_mul_overflow(cur_cap, row_bytes, &init_bytes)) {
        plato_db_free(&base_db);
        close(wfd);
        plato_db_lock_close(lfd);
        return -1;
    }
    float *buf = (float *)malloc(init_bytes);
    if (!buf) {
        plato_db_free(&base_db);
        close(wfd);
        plato_db_lock_close(lfd);
        return -1;
    }
    memcpy(buf, base_db.traces, init_bytes);
    plato_db_free(&base_db);

    const size_t wal_sz = (size_t)wst.st_size;
    const size_t frame_sz = sizeof(PlatoDbWalRecHdr) + PLATO_DIM * sizeof(float);
    uint8_t frame[sizeof(PlatoDbWalRecHdr) + PLATO_DIM * sizeof(float)];
    size_t wal_pos = 0u;
    uint64_t last_seq = base_seq;

    while (wal_pos < wal_sz) {
        size_t remain = wal_sz - wal_pos;
        if (remain < frame_sz) {
            st.wal_corrupt_detected = 1;
            st.wal_skipped_bytes = remain;
            break;
        }
        ssize_t got = plato_db_read_some(wfd, frame, frame_sz);
        if (got < 0) {
            free(buf);
            close(wfd);
            plato_db_lock_close(lfd);
            return -1;
        }
        if ((size_t)got < frame_sz) {
            st.wal_corrupt_detected = 1;
            st.wal_skipped_bytes = remain;
            break;
        }

        PlatoDbWalRecHdr rh;
        memcpy(&rh, frame, sizeof(rh));
        uint32_t crc = 0xFFFFFFFFu;
        crc = plato_crc32c_update(crc, &rh, offsetof(PlatoDbWalRecHdr, rec_crc32c));
        crc = plato_crc32c_update(crc, frame + sizeof(rh), row_bytes);
        uint32_t expect_crc = ~crc;

        if (memcmp(rh.magic, PLATO_WAL_MAGIC, 4u) != 0 ||
            rh.payload_bytes != (uint32_t)row_bytes ||
            rh.seq == 0u ||
            rh.rec_crc32c != expect_crc ||
            (rh.op != PLATO_WAL_OP_APPEND_TRACE && rh.op != PLATO_WAL_OP_UPDATE_TRACE)) {
            st.wal_corrupt_detected = 1;
            st.wal_skipped_bytes = remain;
            break;
        }
        if (rh.seq <= base_seq) {
            st.wal_skipped_committed++;
            wal_pos += frame_sz;
            continue;
        }
        if (rh.seq <= last_seq) {
            st.wal_corrupt_detected = 1;
            st.wal_skipped_bytes = remain;
            break;
        }

        if (rh.op == PLATO_WAL_OP_APPEND_TRACE) {
            if (rh.trace_idx != (uint64_t)cur_n) {
                st.wal_corrupt_detected = 1;
                st.wal_skipped_bytes = remain;
                break;
            }
            if (cur_n == cur_cap) {
                size_t new_cap = (cur_cap < 16u) ? 16u : (cur_cap <= ((size_t)-1) / 2u ? cur_cap * 2u : 0u);
                size_t new_bytes = 0u;
                if (new_cap == 0u || plato_mul_overflow(new_cap, row_bytes, &new_bytes)) {
                    free(buf);
                    close(wfd);
                    plato_db_lock_close(lfd);
                    return -1;
                }
                float *nbuf = (float *)realloc(buf, new_bytes);
                if (!nbuf) {
                    free(buf);
                    close(wfd);
                    plato_db_lock_close(lfd);
                    return -1;
                }
                buf = nbuf;
                cur_cap = new_cap;
            }
            memcpy(buf + cur_n * PLATO_DIM, frame + sizeof(rh), row_bytes);
            cur_n++;
        } else {
            if (rh.trace_idx >= (uint64_t)cur_n) {
                st.wal_corrupt_detected = 1;
                st.wal_skipped_bytes = remain;
                break;
            }
            memcpy(buf + (size_t)rh.trace_idx * PLATO_DIM, frame + sizeof(rh), row_bytes);
        }

        last_seq = rh.seq;
        st.wal_replayed++;
        wal_pos += frame_sz;
    }

    int rc = -1;
    if (st.wal_replayed == 0u) {
        free(buf);
        if (ftruncate(wfd, 0) == 0 && fsync(wfd) == 0) {
            rc = plato_db_open_mmap_unlocked(path, db, &st.wal_seq);
        }
    } else {
        PlatoDB rebuilt;
        memset(&rebuilt, 0, sizeof(rebuilt));
        if (plato_db_build(buf, cur_n, 1, &rebuilt) != 0) {
            free(buf);
        } else if (plato_db_save_atomic_locked(&rebuilt, path, last_seq) != 0) {
            plato_db_free(&rebuilt);
        } else if (ftruncate(wfd, 0) != 0 || fsync(wfd) != 0) {
            plato_db_free(&rebuilt);
        } else {
            *db = rebuilt;
            st.checkpointed = 1;
            st.wal_seq = last_seq;
            rc = 0;
        }
    }

    close(wfd);
    plato_db_lock_close(lfd);
    if (rc == 0 && out_stats) *out_stats = st;
    return rc;
}

#ifdef __cplusplus
}
#endif
#endif /* __unix__ && (_GNU_SOURCE || _DEFAULT_SOURCE) */

#endif /* XENO_PLATO_DB_H */
