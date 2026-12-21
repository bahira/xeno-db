#define _POSIX_C_SOURCE 200809L
#include "xenodb_omega.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int run_case(const char *label, size_t n, size_t tile_rows, size_t k, int skewed) {
    float *col = (float *)malloc(n * sizeof(float));
    if (!col) return 1;
    uint64_t rng = 0x1122334455667788ULL;
    for (size_t i = 0; i < n; i++) {
        rng = splitmix64(rng);
        float base = (float)(rng & 0xFFFFu) / 65536.0f;
        if (skewed) {
            size_t tile = i / tile_rows;
            col[i] = (tile == 42 || tile == 137) ? (100.0f + base * 50.0f) : (base * 10.0f);
        } else {
            col[i] = base * 100.0f;
        }
    }

    XdbOmegaTile *tiles = NULL;
    size_t n_tiles = 0;
    if (xdb_omega_build_tiles(col, n, tile_rows, &tiles, &n_tiles) != 0) {
        free(col);
        return 2;
    }

    XdbTopKItem *fast_top = (XdbTopKItem *)malloc(k * sizeof(XdbTopKItem));
    XdbTopKItem *ref_top = (XdbTopKItem *)malloc(k * sizeof(XdbTopKItem));
    XdbOmegaStats st;

    double t0 = now_ms();
    int rc = xenodb_topk_certified(col, tiles, n_tiles, k, 1, fast_top, &st);
    double dt_fast = now_ms() - t0;
    if (rc != 0) {
        fprintf(stderr, "FAIL %s: rc=%d\n", label, rc);
        return 3;
    }

    double t1 = now_ms();
    size_t filled = 0;
    for (size_t i = 0; i < n; i++) xdb_topk_insert(ref_top, &filled, k, col[i], i);
    double dt_ref = now_ms() - t1;

    for (size_t j = 0; j < k; j++) {
        if (fast_top[j].idx != ref_top[j].idx || fast_top[j].val != ref_top[j].val) {
            fprintf(stderr, "FAIL %s: mismatch at %zu\n", label, j);
            return 4;
        }
    }

    /* Verify CRC corruption rejection */
    col[tiles[42].start] += 1.0f;
    if (skewed && xenodb_topk_certified(col, tiles, n_tiles, k, 1, fast_top, NULL) != -2) {
        fprintf(stderr, "FAIL %s: CRC corruption not rejected\n", label);
        return 5;
    }

    double pruned_pct = 100.0 * (double)st.tiles_pruned / (double)st.tiles_total;
    printf("PASS S7 %-16s rows=%zu pruned=%zu/%zu (%.1f%%) scanned=%zu cert=%.3f ms brute=%.3f ms exact=0-drift\n",
           label, n, st.tiles_pruned, st.tiles_total, pruned_pct, st.rows_scanned, dt_fast, dt_ref);
    free(col);
    free(tiles);
    free(fast_top);
    free(ref_top);
    return 0;
}

int main(void) {
    const size_t N = 1024u * 1024u; /* 1M FP32 rows (4 MiB) */
    if (run_case("skewed-hot-2", N, 4096, 8, 1) != 0) return 1;
    if (run_case("uniform-dense", N, 4096, 8, 0) != 0) return 2;
    return 0;
}
