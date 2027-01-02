#include "xenodb.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}

int main(void) {
    const size_t N = 16ULL * 1024 * 1024; // 16.77M rows (32.0 MiB BF16)
    uint16_t* col = malloc(N * 2);
    if (!col) return 1;
    uint64_t rng = 0x1122334455667788ULL;
    for (size_t i = 0; i < N; i++) {
        rng = splitmix64(rng);
        size_t tile = i / XDB_TILE_ROWS;
        float v;
        if ((tile % 20) == 7) { // 5% hot anomaly tiles
            v = ((rng % 10) == 0) ? (120.0f + (float)(rng & 0x1F)) : (12.0f + ((float)(rng & 0x7F)/64.0f));
        } else {
            v = 8.0f + ((float)(rng & 0xFF) / 128.0f); // nominal [8..10]
        }
        col[i] = (uint16_t)(f2u(v) >> 16);
    }

    const char* db_path = "sensors.xenodb";
    if (xenodb_write_bf16(db_path, col, N) != 0) { free(col); return 1; }

    // Verify lossless roundtrip memcmp == 0!
    uint16_t* rec = malloc(N * 2); size_t out_n = 0;
    if (!rec) { free(col); return 1; }
    double tra0 = now_s();
    if (xenodb_read_all_bf16(db_path, rec, N, &out_n) != 0) { free(col); free(rec); return 1; }
    int ok_rt = (out_n == N && memcmp(col, rec, N * 2) == 0);
    // Fair baseline for pushdown: decompress everything, then scan.
    uint64_t ra_cnt = 0; double ra_sum = 0.0;
    for (size_t i = 0; i < out_n; i++) { float vf = u2f((uint32_t)rec[i] << 16); if (vf >= 64.0f) { ra_cnt++; ra_sum += (double)vf; } }
    double dt_ra = now_s() - tra0;

    // Raw baseline scan
    double t0 = now_s();
    uint64_t gt_cnt = 0; double gt_sum = 0.0;
    for (size_t i = 0; i < N; i++) {
        float vf = u2f((uint32_t)col[i] << 16);
        if (vf >= 64.0f) { gt_cnt++; gt_sum += (double)vf; }
    }
    double dt_raw = now_s() - t0;

    // XenoDB Zero-Decompression Pushdown Query
    XenoDbStats st;
    double t1 = now_s();
    if (xenodb_query_ge(db_path, 64.0f, &st) != 0) { free(col); free(rec); return 1; }
    double dt_xdb = now_s() - t1;

    FILE* fp = fopen(db_path, "rb");
    if (!fp || fseek(fp, 0, SEEK_END) != 0) { if (fp) fclose(fp); free(col); free(rec); return 1; }
    long fsz = ftell(fp);
    fclose(fp);
    if (fsz <= 0) { free(col); free(rec); return 1; }
    int ok_q = (st.count == gt_cnt && fabs(st.sum - gt_sum) < 1e-6);
    int ok_ra = (ra_cnt == gt_cnt && fabs(ra_sum - gt_sum) < 1e-6);
    printf("[libxenodb.so Disk OLAP] 32.0 MiB -> %.2f MiB (%.2f%%) | Roundtrip memcmp==0: %s\n",
           fsz/(1024.0*1024.0), 100.0*fsz/(N*2.0), ok_rt ? "EXACT" : "FAIL");
    printf("  Query WHERE x>=64.0: Raw=%.2f ms vs XenoDB=%.2f ms (x%.2f!) | Pruned=%llu/%llu tiles | COUNT=%llu (%s)\n",
           dt_raw*1e3, dt_xdb*1e3, dt_raw/dt_xdb,
           (unsigned long long)st.tiles_pruned_max, (unsigned long long)st.tiles_total,
           (unsigned long long)st.count, ok_q ? "EXACT" : "FAIL");
    printf("  Fair baseline: full decompress+scan=%.2f ms vs XenoDB=%.2f ms (x%.2f) | COUNT=%llu (%s)\n",
           dt_ra*1e3, dt_xdb*1e3, dt_ra/dt_xdb, (unsigned long long)ra_cnt, ok_ra ? "EXACT" : "FAIL");
    // Amortized: the first query maps the store (cold page faults); later ones
    // reuse the persistent mapping and only pay the per-tile decode.
    XenoDbStats st2; double tw = now_s();
    for (int r = 0; r < 50; r++) {
        if (xenodb_query_ge(db_path, 64.0f, &st2) != 0) { free(col); free(rec); return 1; }
    }
    double dt_warm = (now_s() - tw) / 50;
    int ok_w = (st2.count == gt_cnt && fabs(st2.sum - gt_sum) < 1e-6);
    printf("  Repeat (persistent map): cold first=%.2f ms, warm avg=%.2f ms/query (x%.1f) | COUNT=%llu (%s)\n",
           dt_xdb*1e3, dt_warm*1e3, dt_xdb/dt_warm, (unsigned long long)st2.count, ok_w ? "EXACT" : "FAIL");

    // Cache invalidation: rewrite the store with different data and query again.
    // If the persistent mapping were stale, COUNT would stay the old one.
    uint16_t* col2 = malloc(N * 2);
    if (!col2) { free(col); free(rec); return 1; }
    for (size_t i = 0; i < N; i++) col2[i] = (uint16_t)(f2u(200.0f + (float)(i & 0x3F)) >> 16); // all >= 64
    if (xenodb_write_bf16(db_path, col2, N) != 0) { free(col2); free(col); free(rec); return 1; }
    uint64_t gt2 = 0; double gs2 = 0.0;
    for (size_t i = 0; i < N; i++) { float vf = u2f((uint32_t)col2[i] << 16); if (vf >= 64.0f) { gt2++; gs2 += (double)vf; } }
    XenoDbStats st3;
    if (xenodb_query_ge(db_path, 64.0f, &st3) != 0) { free(col2); free(col); free(rec); return 1; }
    int ok_inv = (st3.count == gt2 && fabs(st3.sum - gs2) < 1e-3);
    printf("  Cache invalidation (rewrite): COUNT=%llu == %llu, sum_err=%.2e (%s)\n",
           (unsigned long long)st3.count, (unsigned long long)gt2, fabs(st3.sum - gs2), ok_inv ? "OK" : "STALE");
    free(col2);
    free(col); free(rec);
    return (!ok_rt || !ok_q || !ok_ra || !ok_w || !ok_inv) ? 1 : 0;
}
