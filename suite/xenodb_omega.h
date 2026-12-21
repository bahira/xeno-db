/*
 * S7 XENO-DB-OMEGA-OLAP: Certified exact TOP-K branch-and-bound over columnar
 * BF16/FP32 tiles with CRC32C chunk verification.
 *
 * Strictly clean-room (zero MITNC-1.0 code copied).
 * Each tile stores exact [min_val, max_val] bounds and a CRC32C checksum.
 * During xenodb_topk_certified():
 *   - Tiles are sorted by descending max_val.
 *   - Once k exact values are collected, any tile with max_val < kth_val
 *     (or max_val == kth_val and tile_start > kth_idx) is strictly pruned
 *     without scanning its rows!
 *   - Guarantees 0 top-k error vs full table scan (lowest-index tie-break).
 */
#ifndef XENO_DB_OMEGA_H
#define XENO_DB_OMEGA_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XDB_OMEGA_CRC32C_POLY 0x82F63B78u

static inline uint32_t xdb_crc32c(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (XDB_OMEGA_CRC32C_POLY & mask);
        }
    }
    return ~crc;
}

typedef struct {
    size_t start;
    size_t end;
    float min_val;
    float max_val;
    uint32_t crc32c;
} XdbOmegaTile;

typedef struct {
    size_t tiles_total;
    size_t tiles_pruned;
    size_t rows_scanned;
    size_t crc_errors;
} XdbOmegaStats;

typedef struct {
    float val;
    size_t idx;
} XdbTopKItem;

static inline int xdb_omega_build_tiles(
    const float *col,
    size_t n_rows,
    size_t tile_rows,
    XdbOmegaTile **out_tiles,
    size_t *out_n_tiles
) {
    if (!col || n_rows == 0 || tile_rows == 0 || !out_tiles || !out_n_tiles) return -1;
    size_t n_tiles = (n_rows + tile_rows - 1u) / tile_rows;
    XdbOmegaTile *tiles = (XdbOmegaTile *)malloc(n_tiles * sizeof(XdbOmegaTile));
    if (!tiles) return -1;
    for (size_t t = 0; t < n_tiles; t++) {
        size_t s = t * tile_rows;
        size_t e = s + tile_rows;
        if (e > n_rows) e = n_rows;
        float mn = col[s], mx = col[s];
        for (size_t i = s + 1; i < e; i++) {
            if (col[i] < mn) mn = col[i];
            if (col[i] > mx) mx = col[i];
        }
        tiles[t].start = s;
        tiles[t].end = e;
        tiles[t].min_val = mn;
        tiles[t].max_val = mx;
        tiles[t].crc32c = xdb_crc32c(col + s, (e - s) * sizeof(float));
    }
    *out_tiles = tiles;
    *out_n_tiles = n_tiles;
    return 0;
}

static inline int xdb_item_better(float va, size_t ia, float vb, size_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

static inline void xdb_topk_insert(XdbTopKItem *top, size_t *filled, size_t k, float v, size_t idx) {
    if (*filled < k) {
        size_t pos = (*filled)++;
        top[pos].val = v;
        top[pos].idx = idx;
        while (pos > 0 && xdb_item_better(top[pos].val, top[pos].idx, top[pos - 1].val, top[pos - 1].idx)) {
            XdbTopKItem tmp = top[pos];
            top[pos] = top[pos - 1];
            top[pos - 1] = tmp;
            pos--;
        }
    } else if (xdb_item_better(v, idx, top[k - 1].val, top[k - 1].idx)) {
        size_t pos = k - 1;
        top[pos].val = v;
        top[pos].idx = idx;
        while (pos > 0 && xdb_item_better(top[pos].val, top[pos].idx, top[pos - 1].val, top[pos - 1].idx)) {
            XdbTopKItem tmp = top[pos];
            top[pos] = top[pos - 1];
            top[pos - 1] = tmp;
            pos--;
        }
    }
}

static const XdbOmegaTile *g_xdb_sort_tiles = NULL;
static int xdb_cmp_tile_desc(const void *a, const void *b) {
    size_t ia = *(const size_t *)a;
    size_t ib = *(const size_t *)b;
    float ma = g_xdb_sort_tiles[ia].max_val;
    float mb = g_xdb_sort_tiles[ib].max_val;
    if (ma != mb) return (ma > mb) ? -1 : 1;
    if (g_xdb_sort_tiles[ia].start < g_xdb_sort_tiles[ib].start) return -1;
    return (g_xdb_sort_tiles[ia].start > g_xdb_sort_tiles[ib].start) ? 1 : 0;
}

static inline int xenodb_topk_certified(
    const float *col,
    const XdbOmegaTile *tiles,
    size_t n_tiles,
    size_t k,
    int verify_crc,
    XdbTopKItem *out_top,
    XdbOmegaStats *stats
) {
    if (!col || !tiles || n_tiles == 0 || k == 0 || !out_top) return -1;
    size_t *order = (size_t *)malloc(n_tiles * sizeof(size_t));
    if (!order) return -1;
    for (size_t t = 0; t < n_tiles; t++) order[t] = t;
    g_xdb_sort_tiles = tiles;
    qsort(order, n_tiles, sizeof(size_t), xdb_cmp_tile_desc);
    g_xdb_sort_tiles = NULL;

    size_t filled = 0;
    XdbOmegaStats st = {n_tiles, 0, 0, 0};

    for (size_t oi = 0; oi < n_tiles; oi++) {
        const XdbOmegaTile *tl = &tiles[order[oi]];
        if (filled == k) {
            float kth_val = out_top[k - 1].val;
            size_t kth_idx = out_top[k - 1].idx;
            if (tl->max_val < kth_val || (tl->max_val == kth_val && tl->start > kth_idx)) {
                st.tiles_pruned++;
                continue;
            }
        }
        if (verify_crc) {
            uint32_t crc = xdb_crc32c(col + tl->start, (tl->end - tl->start) * sizeof(float));
            if (crc != tl->crc32c) {
                st.crc_errors++;
                free(order);
                return -2;
            }
        }
        for (size_t i = tl->start; i < tl->end; i++) {
            xdb_topk_insert(out_top, &filled, k, col[i], i);
            st.rows_scanned++;
        }
    }
    free(order);
    if (stats) *stats = st;
    return (filled == k) ? 0 : -1;
}

#ifdef __cplusplus
}
#endif
#endif
