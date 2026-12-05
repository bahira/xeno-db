// xenodb.c - XENO columnar store: RoPE-predicted tiles + metadata-only SQL.
// Built as a shared library and driven by xenodb_demo.py through ctypes.
//
// Build:
//   Linux:   gcc -shared -fPIC -O3 -mavx2 -mfma -ffp-contract=off -fopenmp xenodb.c -lm -o libxenodb.so
//   Windows: gcc -shared -O3 -mavx2 -mfma -ffp-contract=off -fopenmp xenodb.c -lm -o xenodb.dll -Wl,--export-all-symbols
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#include <psapi.h>
#else
#include <sys/mman.h>
#endif
#include <immintrin.h>
#include <omp.h>

#define TS_T 256
#define TS_D 64
#define TILE_FLOATS (TS_T * TS_D)
#define TILE_BYTES  (TILE_FLOATS * 4ULL)
#define QBYTES_LEN  ((TS_T - 1) * TS_D / 4)

#ifdef _WIN32
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void  afree(void* p) { _aligned_free(p); }
static void* arena_alloc(size_t n) { return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
static void  arena_free(void* p, size_t n) { (void)n; if (p) VirtualFree(p, 0, MEM_RELEASE); }
#else
static void* amalloc(size_t n, size_t a) { void* p; if (posix_memalign(&p, a, n)) return NULL; return p; }
static void  afree(void* p) { free(p); }
static void* arena_alloc(size_t n) { void* p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); return p == MAP_FAILED ? NULL : p; }
static void  arena_free(void* p, size_t n) { if (p) munmap(p, n); }
#endif

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static __attribute__((aligned(32))) double g_vc[TS_D], g_vs[TS_D], g_cph[TS_D / 2], g_sph[TS_D / 2];
static int g_init = 0;

static void init_tables(void) {
    if (g_init) return;
    for (int k = 0; k < TS_D / 2; k++) {
        double th = pow(10000.0, -2.0 * (double)k / (double)TS_D);
        double ct = cos(th), st = sin(th);
        g_vc[2 * k] = ct; g_vc[2 * k + 1] = ct;
        g_vs[2 * k] = -st; g_vs[2 * k + 1] = st;
        g_cph[k] = cos(0.3 * (double)k);
        g_sph[k] = sin(0.3 * (double)k);
    }
    g_init = 1;
}

static int is_anom_tile(uint64_t tid, int* ot, int* od, float* oval) {
    uint64_t h = splitmix64(tid ^ 0x1122334455667788ULL);
    if ((h % 1310ULL) == 42ULL) {
        if (ot) *ot = (int)((h >> 16) % (TS_T - 2)) + 2;
        if (od) *od = (int)((h >> 24) % TS_D);
        if (oval) *oval = 22.0f + (float)(h & 0xFF) * 0.25f;
        return 1;
    }
    return 0;
}

static void gen_tile(uint64_t tid, float* out) {
    uint64_t h = splitmix64(tid + 3);
    float amp = 0.5f + 0.5f * (float)((h & 0xFF) / 255.0);
    double ph0 = (double)((h >> 8) & 0xFFFF) * (6.283185307179586 / 65536.0);
    double c0 = amp * cos(ph0), s0 = amp * sin(ph0);
    __attribute__((aligned(32))) double xy[TS_D];
    for (int k = 0; k < TS_D / 2; k++) {
        xy[2 * k]     = c0 * g_cph[k] - s0 * g_sph[k];
        xy[2 * k + 1] = s0 * g_cph[k] + c0 * g_sph[k];
        out[2 * k] = (float)xy[2 * k]; out[2 * k + 1] = (float)xy[2 * k + 1];
    }
    for (int t = 1; t < TS_T; t++) {
        float* cur = out + t * TS_D;
        for (int i = 0; i < TS_D; i += 4) {
            __m256d v = _mm256_load_pd(xy + i);
            __m256d vs = _mm256_permute_pd(v, 0x5);
            __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
            _mm256_store_pd(xy + i, nxt);
            _mm_storeu_ps(cur + i, _mm256_cvtpd_ps(nxt));
        }
    }
    int ft, fd; float fv;
    if (is_anom_tile(tid, &ft, &fd, &fv)) out[ft * TS_D + fd] = fv;
}

static inline size_t enc_sv(int32_t v, uint8_t* dst) {
    uint32_t z = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
    size_t n = 0; while (z >= 0x80U) { dst[n++] = (z & 0x7FU) | 0x80U; z >>= 7; } dst[n++] = (uint8_t)z; return n;
}
static inline int32_t dec_sv(const uint8_t** p) {
    const uint8_t* s = *p; uint32_t z = 0; int sh = 0;
    while (1) { uint8_t b = *s++; z |= (uint32_t)(b & 0x7FU) << sh; if (!(b & 0x80U)) break; sh += 7; }
    *p = s; return (int32_t)((z >> 1) ^ (0U - (z & 1U)));
}

typedef struct {
    uint64_t offset;
    float    min_v;
    float    max_v;
    double   sum_v;
    uint32_t max_ulp_res;
} TileStat;

typedef struct {
    uint64_t  num_tiles;
    uint8_t*  arena;
    size_t    arena_cap;
    size_t    arena_used;
    TileStat* stats;
} XenoDB;

static size_t compress_ts_tile(const float* tile, uint8_t* out, TileStat* st) {
    float mn = tile[0], mx = tile[0];
    double sum = 0.0;
    for (int i = 0; i < TILE_FLOATS; i++) {
        float v = tile[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += (double)v;
    }
    st->min_v = mn; st->max_v = mx; st->sum_v = sum;

    memcpy(out, tile, TS_D * sizeof(float));
    uint8_t* qbytes = out + 260;
    uint8_t* exc    = qbytes + QBYTES_LEN;
    size_t   exc_b  = 0;
    uint32_t s_idx  = 0, max_res = 0;
    uint8_t  cb     = 0; int sh = 0;
    __attribute__((aligned(32))) float prd[TS_D];

    for (int t = 1; t < TS_T; t++) {
        const float* prev = tile + (t - 1) * TS_D;
        const float* cur  = tile + t * TS_D;
        for (int i = 0; i < TS_D; i += 4) {
            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
            __m256d vs = _mm256_permute_pd(v, 0x5);
            __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
            _mm_store_ps(prd + i, _mm256_cvtpd_ps(nxt));
        }
        for (int d = 0; d < TS_D; d++) {
            int32_t diff = (int32_t)((uint32_t)phi32(f2u(cur[d])) - (uint32_t)phi32(f2u(prd[d])));
            uint32_t ad = (uint32_t)(diff < 0 ? -diff : diff);
            if (ad > max_res) max_res = ad;
            uint8_t code = (diff == 0) ? 0 : (diff == -1 ? 1 : (diff == 1 ? 2 : 3));
            if (code == 3) exc_b += enc_sv(diff, exc + exc_b);
            cb |= (uint8_t)(code << sh); sh += 2;
            if (sh == 8) { qbytes[s_idx >> 2] = cb; cb = 0; sh = 0; }
            s_idx++;
        }
    }
    st->max_ulp_res = max_res;
    uint32_t eb32 = (uint32_t)exc_b;
    memcpy(out + 256, &eb32, 4);
    return 260 + QBYTES_LEN + exc_b;
}

static void decompress_ts_tile(const uint8_t* in, float* tile) {
    memcpy(tile, in, TS_D * sizeof(float));
    const uint8_t* qbytes = in + 260;
    const uint8_t* ep     = qbytes + QBYTES_LEN;
    __attribute__((aligned(32))) float prd[TS_D];
    uint32_t s_idx = 0;
    for (int t = 1; t < TS_T; t++) {
        const float* prev = tile + (t - 1) * TS_D;
        float* cur = tile + t * TS_D;
        for (int i = 0; i < TS_D; i += 4) {
            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(prev + i));
            __m256d vs = _mm256_permute_pd(v, 0x5);
            __m256d nxt = _mm256_fmadd_pd(vs, _mm256_load_pd(g_vs + i), _mm256_mul_pd(v, _mm256_load_pd(g_vc + i)));
            _mm_store_ps(prd + i, _mm256_cvtpd_ps(nxt));
        }
        for (int d = 0; d < TS_D; d++) {
            uint8_t code = (qbytes[s_idx >> 2] >> ((s_idx & 3U) * 2U)) & 3U;
            int32_t diff = (code == 0) ? 0 : ((code == 1) ? -1 : ((code == 2) ? 1 : dec_sv(&ep)));
            uint32_t u = phi32_inv((int32_t)((uint32_t)phi32(f2u(prd[d])) + (uint32_t)diff));
            memcpy(&cur[d], &u, 4);
            s_idx++;
        }
    }
}

XenoDB* xenodb_create(uint64_t num_tiles) {
    init_tables();
    XenoDB* db = calloc(1, sizeof(XenoDB));
    db->num_tiles = num_tiles;
    db->arena_cap = 1350ULL * 1024 * 1024;
    db->arena = arena_alloc(db->arena_cap);
    db->stats = malloc(num_tiles * sizeof(TileStat));

    const uint64_t BATCH = 2048;
    float* t_raw[8]; for (int th = 0; th < 8; th++) t_raw[th] = amalloc(TILE_BYTES, 32);
    uint8_t* slab = malloc(BATCH * 8192);
    uint32_t lens[BATCH];

    uint64_t off = 0;
    for (uint64_t b = 0; b < num_tiles; b += BATCH) {
        uint64_t cnt = (b + BATCH <= num_tiles) ? BATCH : (num_tiles - b);
        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static)
        for (uint64_t i = 0; i < cnt; i++) {
            int th = omp_get_thread_num();
            uint64_t gid = b + i;
            gen_tile(gid, t_raw[th]);
            lens[i] = (uint32_t)compress_ts_tile(t_raw[th], slab + i * 8192, &db->stats[gid]);
        }
        for (uint64_t i = 0; i < cnt; i++) {
            uint64_t gid = b + i;
            memcpy(db->arena + off, slab + i * 8192, lens[i]);
            db->stats[gid].offset = off;
            off += lens[i];
        }
    }
    db->arena_used = off;
    free(slab); for (int th = 0; th < 8; th++) afree(t_raw[th]);
    return db;
}

uint64_t xenodb_used_bytes(XenoDB* db) { return db->arena_used; }

void xenodb_agg_all(XenoDB* db, uint64_t* out_cnt, double* out_sum, float* out_min, float* out_max) {
    double s = 0.0; float mn = 1e30f, mx = -1e30f;
    #pragma omp parallel for num_threads(omp_get_max_threads()) reduction(+:s) reduction(min:mn) reduction(max:mx)
    for (uint64_t i = 0; i < db->num_tiles; i++) {
        s += db->stats[i].sum_v;
        if (db->stats[i].min_v < mn) mn = db->stats[i].min_v;
        if (db->stats[i].max_v > mx) mx = db->stats[i].max_v;
    }
    *out_cnt = db->num_tiles * TILE_FLOATS;
    *out_sum = s; *out_min = mn; *out_max = mx;
}

void xenodb_query_gt(XenoDB* db, float thresh, uint64_t* out_cnt, float* out_max, uint64_t* out_pruned) {
    uint64_t cnt = 0, pruned = 0;
    float mx = -1e30f;
    #pragma omp parallel num_threads(omp_get_max_threads()) reduction(+:cnt,pruned) reduction(max:mx)
    {
        float dec[TILE_FLOATS];
        #pragma omp for schedule(dynamic, 1024)
        for (uint64_t i = 0; i < db->num_tiles; i++) {
            if (db->stats[i].max_v <= thresh) { pruned++; continue; }
            decompress_ts_tile(db->arena + db->stats[i].offset, dec);
            for (int k = 0; k < TILE_FLOATS; k++) {
                if (dec[k] > thresh) { cnt++; if (dec[k] > mx) mx = dec[k]; }
            }
        }
    }
    *out_cnt = cnt; *out_max = mx; *out_pruned = pruned;
}

uint64_t xenodb_anomaly_mri(XenoDB* db, uint32_t ulp_thresh) {
    uint64_t hits = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) reduction(+:hits)
    for (uint64_t i = 0; i < db->num_tiles; i++) {
        if (db->stats[i].max_ulp_res >= ulp_thresh) hits++;
    }
    return hits;
}

int xenodb_verify_tile(XenoDB* db, uint64_t tid, float* out_buf) {
    float ref[TILE_FLOATS];
    gen_tile(tid, ref);
    decompress_ts_tile(db->arena + db->stats[tid].offset, out_buf);
    return memcmp(ref, out_buf, TILE_BYTES) == 0 ? 1 : 0;
}

uint64_t xenodb_peak_rss_kb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) ? (uint64_t)(pmc.PeakWorkingSetSize / 1024) : 0;
#else
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256]; long val = 0;
    while (fgets(line, sizeof(line), f)) if (strncmp(line, "VmHWM:", 6) == 0) { sscanf(line + 6, "%ld", &val); break; }
    fclose(f);
    return (uint64_t)val;
#endif
}

void xenodb_free(XenoDB* db) {
    arena_free(db->arena, db->arena_cap);
    free(db->stats);
    free(db);
}
