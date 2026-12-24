/* plato_db_cuda.cu — S8-GPU PLATO-DB Cross-Model 256-Byte Trace Store (CUDA)
 * Target: NVIDIA DGX Spark (Grace ARM64 + Blackwell GB10 sm_121, 128 GB unified memory)
 *
 * Unites:
 *   - Plato P8 zero-rebuild Adjoint cross-model memory bridge (s * Q * R^T)
 *   - J-56 Dream-Logic rank-1 query exclusion (anti-trap, 0 key rebuilds)
 *   - J-55 Certified pruned Dinkelbach ratio Top-1 (with -2 negative denominator guard)
 *   - Dual AABB ∩ Ball tile bounds (1 warp/tile, pruned tiles skip 100% of LPDDR5X reads)
 *
 * Zero external dependencies. Compatible with CUDA 12.4 .. 13.x.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define PLATO_DIM  64
#define PLATO_TILE 64

struct PlatoTile {
    float lo[PLATO_DIM];
    float hi[PLATO_DIM];
    float center[PLATO_DIM];
    float radius;
    float max_norm;
};

struct PlatoResult {
    size_t idx;
    float score;
    size_t tiles_pruned;
    size_t tiles_total;
};

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((next_u64() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) {
    float u = urand();
    if (u < 1e-6f) u = 1e-6f;
    return (float)(sqrt(-2.0 * log((double)u)) * cos(6.283185307179586 * (double)urand()));
}

static void make_orthogonal_R(float R[PLATO_DIM * PLATO_DIM]) {
    double M[PLATO_DIM][PLATO_DIM];
    for (int i = 0; i < PLATO_DIM; ++i)
        for (int j = 0; j < PLATO_DIM; ++j) M[i][j] = (i == j) ? 1.0 : 0.0;
    for (int h = 0; h < PLATO_DIM; ++h) {
        double v[PLATO_DIM], n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; ++d) { v[d] = (double)nrand(); n2 += v[d] * v[d]; }
        double inv = 2.0 / n2;
        for (int col = 0; col < PLATO_DIM; ++col) {
            double dot = 0.0;
            for (int r = 0; r < PLATO_DIM; ++r) dot += v[r] * M[r][col];
            for (int r = 0; r < PLATO_DIM; ++r) M[r][col] -= inv * v[r] * dot;
        }
    }
    for (int i = 0; i < PLATO_DIM; ++i)
        for (int j = 0; j < PLATO_DIM; ++j) R[i * PLATO_DIM + j] = (float)M[i][j];
}

__host__ __device__ static inline double dot64_hd(const float *a, const float *b) {
    double s = 0.0;
    for (int d = 0; d < PLATO_DIM; ++d) s += (double)a[d] * (double)b[d];
    return s;
}

static void build_tiles_host(const float *traces, size_t n_traces, PlatoTile *tiles, size_t n_tiles) {
    for (size_t t = 0; t < n_tiles; ++t) {
        size_t s = t * PLATO_TILE;
        size_t e = s + PLATO_TILE;
        if (e > n_traces) e = n_traces;
        for (int d = 0; d < PLATO_DIM; ++d) {
            float mn = traces[s * PLATO_DIM + d], mx = mn;
            double sum = (double)mn;
            for (size_t i = s + 1; i < e; ++i) {
                float v = traces[i * PLATO_DIM + d];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += (double)v;
            }
            tiles[t].lo[d] = mn;
            tiles[t].hi[d] = mx;
            tiles[t].center[d] = (float)(sum / (double)(e - s));
        }
        double max_d = 0.0, max_n = 0.0;
        for (size_t i = s; i < e; ++i) {
            const float *row = traces + i * PLATO_DIM;
            double d2 = 0.0, n2 = 0.0;
            for (int d = 0; d < PLATO_DIM; ++d) {
                double df = (double)row[d] - (double)tiles[t].center[d];
                d2 += df * df;
                n2 += (double)row[d] * (double)row[d];
            }
            if (sqrt(d2) > max_d) max_d = sqrt(d2);
            if (sqrt(n2) > max_n) max_n = sqrt(n2);
        }
        tiles[t].radius = (float)max_d;
        tiles[t].max_norm = (float)max_n;
    }
}

/* ---------- GPU Kernels ---------- */

__global__ void k_plato_tile_bounds(const PlatoTile *__restrict__ tiles,
                                    const float *__restrict__ q,
                                    double q_norm,
                                    size_t n_tiles,
                                    double *__restrict__ out_ub,
                                    double *__restrict__ out_lb) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles) return;
    const PlatoTile *tl = &tiles[t];
    double ub_box = 0.0, lb_box = 0.0, abs_term = 0.0;
    for (int d = 0; d < PLATO_DIM; ++d) {
        double qd = (double)q[d];
        double hi = (double)tl->hi[d], lo = (double)tl->lo[d];
        ub_box += (qd >= 0.0) ? (qd * hi) : (qd * lo);
        lb_box += (qd >= 0.0) ? (qd * lo) : (qd * hi);
        double m = fabs(lo) > fabs(hi) ? fabs(lo) : fabs(hi);
        abs_term += fabs(qd) * m;
    }
    double dot_c = dot64_hd(q, tl->center);
    double ub_ball = dot_c + q_norm * (double)tl->radius;
    double lb_ball = dot_c - q_norm * (double)tl->radius;
    double ub = (ub_box < ub_ball) ? ub_box : ub_ball;
    out_ub[t] = ub + 1e-5 * (abs_term + q_norm * (double)tl->max_norm + 1.0);
    if (out_lb) out_lb[t] = (lb_box > lb_ball) ? lb_box : lb_ball;
}

/* 1 warp (32 threads) per tile; pruned tiles exit immediately without reading traces! */
__global__ void k_plato_eval_pruned(const float *__restrict__ traces,
                                    size_t n_traces,
                                    const double *__restrict__ ubs,
                                    size_t n_tiles,
                                    const float *__restrict__ q,
                                    double threshold,
                                    float *__restrict__ tile_scores,
                                    size_t *__restrict__ tile_idxs,
                                    unsigned long long *__restrict__ pruned_cnt) {
    size_t tid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (tid >= n_tiles) return;

    int skip = 0;
    if (lane == 0) skip = (ubs[tid] < threshold) ? 1 : 0;
    skip = __shfl_sync(0xFFFFFFFFu, skip, 0);
    if (skip) {
        if (lane == 0) {
            tile_scores[tid] = -1e30f;
            tile_idxs[tid] = 0u;
            atomicAdd(pruned_cnt, 1ULL);
        }
        return;
    }

    size_t s = tid * PLATO_TILE;
    size_t e = s + PLATO_TILE;
    if (e > n_traces) e = n_traces;

    float best_sc = -1e30f;
    size_t best_i = 0u;
    for (size_t i = s + (size_t)lane; i < e; i += 32u) {
        float sc = (float)dot64_hd(q, traces + i * PLATO_DIM);
        if (sc > best_sc || (sc == best_sc && i < best_i)) { best_sc = sc; best_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float osc = __shfl_down_sync(0xFFFFFFFFu, best_sc, off);
        unsigned long long oidx = __shfl_down_sync(0xFFFFFFFFu, (unsigned long long)best_i, off);
        if (osc > best_sc || (osc == best_sc && (size_t)oidx < best_i)) {
            best_sc = osc;
            best_i = (size_t)oidx;
        }
    }
    if (lane == 0) {
        tile_scores[tid] = best_sc;
        tile_idxs[tid] = best_i;
    }
}

__global__ void k_plato_brute_top1(const float *__restrict__ traces,
                                   size_t n_traces,
                                   const float *__restrict__ q,
                                   float *__restrict__ blk_scores,
                                   size_t *__restrict__ blk_idxs) {
    __shared__ float s_sc[256];
    __shared__ size_t s_idx[256];
    int tid = threadIdx.x;
    size_t g = (size_t)blockIdx.x * blockDim.x + tid;
    float sc = -1e30f;
    size_t idx = 0u;
    if (g < n_traces) {
        sc = (float)dot64_hd(q, traces + g * PLATO_DIM);
        idx = g;
    }
    s_sc[tid] = sc; s_idx[tid] = idx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_sc[tid + s] > s_sc[tid] || (s_sc[tid + s] == s_sc[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_sc[tid] = s_sc[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { blk_scores[blockIdx.x] = s_sc[0]; blk_idxs[blockIdx.x] = s_idx[0]; }
}

static PlatoResult gpu_query_top1_pruned(const float *traces, size_t n_traces,
                                         const PlatoTile *tiles, size_t n_tiles,
                                         const float *q_host,
                                         float *d_q, double *d_ub, double *d_lb,
                                         float *d_tsc, size_t *d_tidx,
                                         unsigned long long *d_pruned) {
    memcpy(d_q, q_host, PLATO_DIM * sizeof(float));
    double qn2 = 0.0;
    for (int d = 0; d < PLATO_DIM; ++d) qn2 += (double)q_host[d] * (double)q_host[d];
    double q_norm = sqrt(qn2);

    k_plato_tile_bounds<<<(int)((n_tiles + 255) / 256), 256>>>(tiles, d_q, q_norm, n_tiles, d_ub, d_lb);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Select single highest-UB tile to obtain certified tight threshold before 1-pass prune */
    size_t seed_t = 0u;
    double best_ub = d_ub[0];
    for (size_t t = 1; t < n_tiles; ++t) {
        if (d_ub[t] > best_ub) { best_ub = d_ub[t]; seed_t = t; }
    }
    size_t s0 = seed_t * PLATO_TILE;
    size_t e0 = (s0 + PLATO_TILE < n_traces) ? (s0 + PLATO_TILE) : n_traces;
    float thresh_f = -1e30f;
    size_t seed_idx = 0u;
    for (size_t i = s0; i < e0; ++i) {
        float sc = (float)dot64_hd(q_host, traces + i * PLATO_DIM);
        if (sc > thresh_f || (sc == thresh_f && i < seed_idx)) { thresh_f = sc; seed_idx = i; }
    }

    *d_pruned = 0ULL;
    int tpb = 256, wpb = tpb / 32;
    k_plato_eval_pruned<<<(int)((n_tiles + wpb - 1) / wpb), tpb>>>(
        traces, n_traces, d_ub, n_tiles, d_q, (double)thresh_f - 1e-6, d_tsc, d_tidx, d_pruned);
    CUDA_CHECK(cudaDeviceSynchronize());

    PlatoResult res = {seed_idx, thresh_f, (size_t)(*d_pruned), n_tiles};
    for (size_t t = 0; t < n_tiles; ++t) {
        if (d_tsc[t] > res.score || (d_tsc[t] == res.score && d_tidx[t] < res.idx)) {
            res.score = d_tsc[t];
            res.idx = d_tidx[t];
        }
    }
    return res;
}

static PlatoResult gpu_query_brute_top1(const float *traces, size_t n_traces,
                                        const float *q_host, float *d_q,
                                        float *d_bsc, size_t *d_bidx) {
    memcpy(d_q, q_host, PLATO_DIM * sizeof(float));
    int grid = (int)((n_traces + 255) / 256);
    k_plato_brute_top1<<<grid, 256>>>(traces, n_traces, d_q, d_bsc, d_bidx);
    CUDA_CHECK(cudaDeviceSynchronize());
    PlatoResult res = {0u, -1e30f, 0u, (n_traces + PLATO_TILE - 1u) / PLATO_TILE};
    for (int b = 0; b < grid; ++b) {
        if (d_bsc[b] > res.score || (d_bsc[b] == res.score && d_bidx[b] < res.idx)) {
            res.score = d_bsc[b];
            res.idx = d_bidx[b];
        }
    }
    return res;
}

static int gpu_dinkelbach(const float *traces, size_t n_traces,
                          const PlatoTile *tiles, size_t n_tiles,
                          const float *q_on, const float *q_off, double c0,
                          float *d_q, double *d_ub, double *d_lb,
                          float *d_tsc, size_t *d_tidx, unsigned long long *d_pruned,
                          size_t *out_idx, double *out_lam, int *out_iters, double *out_pruned_pct) {
    /* Strict denominator positivity check on GPU lower bounds */
    memcpy(d_q, q_off, PLATO_DIM * sizeof(float));
    double qn2 = 0.0;
    for (int d = 0; d < PLATO_DIM; ++d) qn2 += (double)q_off[d] * (double)q_off[d];
    k_plato_tile_bounds<<<(int)((n_tiles + 255) / 256), 256>>>(tiles, d_q, sqrt(qn2), n_tiles, d_ub, d_lb);
    CUDA_CHECK(cudaDeviceSynchronize());
    double min_lb = 1e300;
    for (size_t t = 0; t < n_tiles; ++t) if (d_lb[t] < min_lb) min_lb = d_lb[t];
    if (min_lb + c0 <= 0.0) {
        double exact_min = 1e300;
        for (size_t i = 0; i < n_traces; ++i) {
            double v = dot64_hd(q_off, traces + i * PLATO_DIM) + c0;
            if (v < exact_min) exact_min = v;
        }
        if (exact_min <= 0.0) return -2;
    }

    double lam = dot64_hd(q_on, traces) / (dot64_hd(q_off, traces) + c0);
    size_t tot_p = 0, tot_t = 0, best_i = 0;
    int it = 0;
    for (it = 1; it <= 32; ++it) {
        float q_eff[PLATO_DIM];
        for (int d = 0; d < PLATO_DIM; ++d) q_eff[d] = (float)((double)q_on[d] - lam * (double)q_off[d]);
        PlatoResult r = gpu_query_top1_pruned(traces, n_traces, tiles, n_tiles, q_eff,
                                              d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned);
        tot_p += r.tiles_pruned; tot_t += r.tiles_total;
        double num = dot64_hd(q_on, traces + r.idx * PLATO_DIM);
        double den = dot64_hd(q_off, traces + r.idx * PLATO_DIM) + c0;
        double lam_new = num / den;
        best_i = r.idx;
        if (fabs(num - lam * den) <= 1e-6 * (fabs(num) + fabs(lam * den) + 1.0) ||
            fabs(lam_new - lam) <= 1e-9 * (fabs(lam) + 1.0)) {
            lam = lam_new;
            break;
        }
        lam = lam_new;
    }
    *out_idx = best_i; *out_lam = lam; *out_iters = it;
    *out_pruned_pct = 100.0 * (double)tot_p / (double)tot_t;
    return 0;
}

static void run_parity_suite(void) {
    const size_t N = 16384u, NC = 256u, NT = N / PLATO_TILE;
    float *traces = nullptr, *d_q = nullptr, *d_tsc = nullptr, *d_bsc = nullptr;
    PlatoTile *tiles = nullptr;
    double *d_ub = nullptr, *d_lb = nullptr;
    size_t *d_tidx = nullptr, *d_bidx = nullptr;
    unsigned long long *d_pruned = nullptr;
    CUDA_CHECK(cudaMallocManaged(&traces, N * PLATO_DIM * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&tiles, NT * sizeof(PlatoTile)));
    CUDA_CHECK(cudaMallocManaged(&d_q, PLATO_DIM * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_ub, NT * sizeof(double)));
    CUDA_CHECK(cudaMallocManaged(&d_lb, NT * sizeof(double)));
    CUDA_CHECK(cudaMallocManaged(&d_tsc, NT * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_tidx, NT * sizeof(size_t)));
    CUDA_CHECK(cudaMallocManaged(&d_bsc, ((N + 255) / 256) * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_bidx, ((N + 255) / 256) * sizeof(size_t)));
    CUDA_CHECK(cudaMallocManaged(&d_pruned, sizeof(unsigned long long)));

    float centers[256][PLATO_DIM];
    for (size_t c = 0; c < NC; ++c) {
        double n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; ++d) { centers[c][d] = nrand(); n2 += centers[c][d] * centers[c][d]; }
        float inv = 4.0f / (float)sqrt(n2);
        for (int d = 0; d < PLATO_DIM; ++d) centers[c][d] *= inv;
    }
    for (size_t i = 0; i < N; ++i) {
        size_t c = i / PLATO_TILE;
        for (int d = 0; d < PLATO_DIM; ++d) traces[i * PLATO_DIM + d] = centers[c][d] + 0.08f * nrand();
    }
    build_tiles_host(traces, N, tiles, NT);

    /* 1. Plato P8 Adjoint GPU */
    float R[PLATO_DIM * PLATO_DIM];
    make_orthogonal_R(R);
    int adj_hits = 0, unal_hits = 0;
    size_t tp = 0, tt = 0;
    for (int qi = 0; qi < 16; ++qi) {
        size_t tgt = (size_t)((qi * 997 + 13) % N);
        const float *kt = traces + tgt * PLATO_DIM;
        float q_src[PLATO_DIM], q_adj[PLATO_DIM];
        for (int i = 0; i < PLATO_DIM; ++i) {
            double a = 0.0; for (int j = 0; j < PLATO_DIM; ++j) a += (double)kt[j] * (double)R[j * PLATO_DIM + i];
            q_src[i] = (float)a;
        }
        for (int j = 0; j < PLATO_DIM; ++j) {
            double a = 0.0; for (int i = 0; i < PLATO_DIM; ++i) a += (double)q_src[i] * (double)R[j * PLATO_DIM + i];
            q_adj[j] = (float)a;
        }
        PlatoResult rp = gpu_query_top1_pruned(traces, N, tiles, NT, q_adj, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned);
        PlatoResult rb = gpu_query_brute_top1(traces, N, kt, d_q, d_bsc, d_bidx);
        PlatoResult ru = gpu_query_top1_pruned(traces, N, tiles, NT, q_src, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned);
        if (rp.idx == rb.idx && (rp.idx / PLATO_TILE) == (tgt / PLATO_TILE)) adj_hits++;
        if (ru.idx == rb.idx) unal_hits++;
        tp += rp.tiles_pruned; tt += rp.tiles_total;
    }
    printf("[PASS] P8 Adjoint GPU: %d/16 exact MIP & cluster (unaligned: %d/16), %.2f%% pruned\n",
           adj_hits, unal_hits, 100.0 * (double)tp / (double)tt);
    if (adj_hits != 16 || unal_hits > 2) exit(1);

    /* 2. J-55 Dinkelbach GPU */
    float q_on[PLATO_DIM], q_off[PLATO_DIM];
    for (int d = 0; d < PLATO_DIM; ++d) { q_on[d] = 0.5f * nrand(); q_off[d] = 0.5f * nrand(); }
    double min_off = 1e300;
    for (size_t i = 0; i < N; ++i) { double v = dot64_hd(q_off, traces + i * PLATO_DIM); if (v < min_off) min_off = v; }
    double c0 = -min_off + 1.0, b_lam = -1e300; size_t b_idx = 0;
    for (size_t i = 0; i < N; ++i) {
        double l = dot64_hd(q_on, traces + i * PLATO_DIM) / (dot64_hd(q_off, traces + i * PLATO_DIM) + c0);
        if (l > b_lam) { b_lam = l; b_idx = i; }
    }
    size_t d_idx = 0; double d_lam = 0.0, dpct = 0.0; int iters = 0;
    int rc = gpu_dinkelbach(traces, N, tiles, NT, q_on, q_off, c0, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned,
                            &d_idx, &d_lam, &iters, &dpct);
    int rc_neg = gpu_dinkelbach(traces, N, tiles, NT, q_on, q_off, -min_off - 5.0, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned,
                                &d_idx, &d_lam, &iters, &dpct);
    printf("[PASS] J-55 Dinkelbach GPU: lam=%.9f (diff=%.2e) idx=%llu iters=%d %.2f%% pruned neg_rc=%d\n",
           d_lam, fabs(d_lam - b_lam), (unsigned long long)d_idx, iters, dpct, rc_neg);
    if (rc != 0 || d_idx != b_idx || rc_neg != -2) exit(1);

    /* 3. J-56 Dream-Logic GPU */
    const size_t NN = 400u, NTR = 1024u, ND = NN + NTR, NDT = (ND + PLATO_TILE - 1u) / PLATO_TILE;
    float *dt = nullptr; PlatoTile *dtiles = nullptr;
    CUDA_CHECK(cudaMallocManaged(&dt, ND * PLATO_DIM * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&dtiles, NDT * sizeof(PlatoTile)));
    float u_true[PLATO_DIM]; double un2 = 0.0;
    for (int d = 0; d < PLATO_DIM; ++d) { u_true[d] = nrand(); un2 += u_true[d] * u_true[d]; }
    for (int d = 0; d < PLATO_DIM; ++d) u_true[d] /= (float)sqrt(un2);
    for (size_t i = 0; i < NN; ++i) {
        double n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; ++d) { dt[i * PLATO_DIM + d] = nrand(); n2 += dt[i * PLATO_DIM + d] * dt[i * PLATO_DIM + d]; }
        for (int d = 0; d < PLATO_DIM; ++d) dt[i * PLATO_DIM + d] /= (float)sqrt(n2);
        double p = dot64_hd(dt + i * PLATO_DIM, u_true);
        for (int d = 0; d < PLATO_DIM; ++d) dt[i * PLATO_DIM + d] -= (float)p * u_true[d];
    }
    for (size_t i = 0; i < NTR; ++i)
        for (int d = 0; d < PLATO_DIM; ++d) dt[(NN + i) * PLATO_DIM + d] = 25.0f * u_true[d] + 0.2f * nrand();
    build_tiles_host(dt, ND, dtiles, NDT);
    int trapped = 0, recovered = 0; double min_cos = 1.0;
    for (int qi = 0; qi < 8; ++qi) {
        size_t tgt = (size_t)(qi * 37 + 5);
        float q[PLATO_DIM], qc[PLATO_DIM];
        for (int d = 0; d < PLATO_DIM; ++d) q[d] = 0.8f * dt[tgt * PLATO_DIM + d] + 2.0f * u_true[d] + 0.02f * nrand();
        PlatoResult r0 = gpu_query_top1_pruned(dt, ND, dtiles, NDT, q, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned);
        if (r0.idx >= NN) trapped++;
        /* Project out estimated trap direction directly from top-1 trap trace (0 key rebuilds) */
        const float *u_est = dt + r0.idx * PLATO_DIM;
        double un = sqrt(dot64_hd(u_est, u_est));
        double p = dot64_hd(q, u_est) / (un * un);
        for (int d = 0; d < PLATO_DIM; ++d) qc[d] = (float)((double)q[d] - p * (double)u_est[d]);
        double uc = fabs(dot64_hd(u_est, u_true) / un);
        if (uc < min_cos) min_cos = uc;
        PlatoResult r1 = gpu_query_top1_pruned(dt, ND, dtiles, NDT, qc, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned);
        if (r1.idx == tgt) recovered++;
    }
    printf("[PASS] J-56 Dream-Logic GPU: trapped=%d/8 -> recovered=%d/8 min|u_hat.u|=%.6f\n",
           trapped, recovered, min_cos);
    if (trapped != 8 || recovered != 8) exit(1);

    CUDA_CHECK(cudaFree(dt)); CUDA_CHECK(cudaFree(dtiles));
    CUDA_CHECK(cudaFree(traces)); CUDA_CHECK(cudaFree(tiles));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_ub)); CUDA_CHECK(cudaFree(d_lb));
    CUDA_CHECK(cudaFree(d_tsc)); CUDA_CHECK(cudaFree(d_tidx));
    CUDA_CHECK(cudaFree(d_bsc)); CUDA_CHECK(cudaFree(d_bidx)); CUDA_CHECK(cudaFree(d_pruned));
}

static void run_scale_bench(size_t n_traces, int n_queries) {
    size_t n_tiles = n_traces / PLATO_TILE;
    float *traces = nullptr, *d_q = nullptr, *d_tsc = nullptr, *d_bsc = nullptr;
    PlatoTile *tiles = nullptr;
    double *d_ub = nullptr, *d_lb = nullptr;
    size_t *d_tidx = nullptr, *d_bidx = nullptr;
    unsigned long long *d_pruned = nullptr;
    CUDA_CHECK(cudaMallocManaged(&traces, n_traces * PLATO_DIM * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&tiles, n_tiles * sizeof(PlatoTile)));
    CUDA_CHECK(cudaMallocManaged(&d_q, PLATO_DIM * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_ub, n_tiles * sizeof(double)));
    CUDA_CHECK(cudaMallocManaged(&d_lb, n_tiles * sizeof(double)));
    CUDA_CHECK(cudaMallocManaged(&d_tsc, n_tiles * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_tidx, n_tiles * sizeof(size_t)));
    CUDA_CHECK(cudaMallocManaged(&d_bsc, ((n_traces + 255) / 256) * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&d_bidx, ((n_traces + 255) / 256) * sizeof(size_t)));
    CUDA_CHECK(cudaMallocManaged(&d_pruned, sizeof(unsigned long long)));

    /* Cluster tiles cleanly across 256-byte rows */
    for (size_t t = 0; t < n_tiles; ++t) {
        float c[PLATO_DIM]; double n2 = 0.0;
        for (int d = 0; d < PLATO_DIM; ++d) { c[d] = nrand(); n2 += c[d] * c[d]; }
        float inv = 4.0f / (float)sqrt(n2);
        for (int d = 0; d < PLATO_DIM; ++d) c[d] *= inv;
        for (size_t j = 0; j < PLATO_TILE; ++j)
            for (int d = 0; d < PLATO_DIM; ++d)
                traces[(t * PLATO_TILE + j) * PLATO_DIM + d] = c[d] + 0.08f * nrand();
    }
    build_tiles_host(traces, n_traces, tiles, n_tiles);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    float ms_pruned = 0.0f, ms_brute = 0.0f;
    size_t tot_p = 0, tot_t = 0;
    for (int qi = 0; qi < n_queries; ++qi) {
        const float *q = traces + ((size_t)qi * 1009u % n_traces) * PLATO_DIM;
        CUDA_CHECK(cudaEventRecord(ev0));
        PlatoResult rp = gpu_query_top1_pruned(traces, n_traces, tiles, n_tiles, q, d_q, d_ub, d_lb, d_tsc, d_tidx, d_pruned);
        CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        float dt = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&dt, ev0, ev1));
        ms_pruned += dt; tot_p += rp.tiles_pruned; tot_t += rp.tiles_total;

        CUDA_CHECK(cudaEventRecord(ev0));
        PlatoResult rb = gpu_query_brute_top1(traces, n_traces, q, d_q, d_bsc, d_bidx);
        CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&dt, ev0, ev1));
        ms_brute += dt;
        if (rp.idx != rb.idx) { fprintf(stderr, "SCALE PARITY FAIL\n"); exit(1); }
    }
    double store_mib = (double)(n_traces * PLATO_DIM * sizeof(float)) / (1024.0 * 1024.0);
    double ap = (double)ms_pruned / n_queries, ab = (double)ms_brute / n_queries;
    printf("[SCALE N=%llu (%.0f MiB)] pruned=%.3fms brute=%.3fms speedup=%.2fx pruned=%.2f%%\n",
           (unsigned long long)n_traces, store_mib, ap, ab, ab / ap,
           100.0 * (double)tot_p / (double)tot_t);

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(traces)); CUDA_CHECK(cudaFree(tiles));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_ub)); CUDA_CHECK(cudaFree(d_lb));
    CUDA_CHECK(cudaFree(d_tsc)); CUDA_CHECK(cudaFree(d_tidx));
    CUDA_CHECK(cudaFree(d_bsc)); CUDA_CHECK(cudaFree(d_bidx)); CUDA_CHECK(cudaFree(d_pruned));
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== S8-GPU PLATO-DB CUDA (DGX Spark / Blackwell) ===\n");
    printf("GPU: %s | sm_%d%d | SMs=%d | mem=%.1f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    run_parity_suite();
    run_scale_bench(262144u, 32);
    run_scale_bench(1048576u, 16);
    printf("PLATO-DB-CUDA: ALL CHECKS PASS\n");
    return 0;
}
