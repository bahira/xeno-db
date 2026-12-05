#define _GNU_SOURCE
#include "xenodb.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline float    bf2f(uint16_t b) { return u2f((uint32_t)b << 16); }

typedef struct __attribute__((packed)) {
    uint32_t magic;      // 'XDB1' = 0x31424458
    uint64_t n_rows;
    uint32_t tile_rows;
    uint32_t n_tiles;
} XdbHeader;

typedef struct __attribute__((packed)) {
    uint64_t offset;
    uint32_t len;
    float    min_val;
    float    max_val;
    double   tile_sum;
} XdbTileDir;

int xenodb_write_bf16(const char* path, const uint16_t* col, size_t n_rows) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t n_tiles = (uint32_t)((n_rows + XDB_TILE_ROWS - 1) / XDB_TILE_ROWS);
    XdbHeader hdr = {0x31424458U, (uint64_t)n_rows, XDB_TILE_ROWS, n_tiles};
    fwrite(&hdr, sizeof(hdr), 1, f);

    XdbTileDir* dir = calloc(n_tiles, sizeof(XdbTileDir));
    long dir_pos = ftell(f);
    fwrite(dir, sizeof(XdbTileDir), n_tiles, f); // placeholder

    uint8_t* tile_buf = malloc(XDB_TILE_ROWS * 4 + 4096);
    uint64_t cur_off = (uint64_t)dir_pos + (uint64_t)n_tiles * sizeof(XdbTileDir);

    for (uint32_t t = 0; t < n_tiles; t++) {
        size_t start = (size_t)t * XDB_TILE_ROWS;
        size_t cnt_r = (start + XDB_TILE_ROWS <= n_rows) ? XDB_TILE_ROWS : (n_rows - start);
        const uint16_t* w = col + start;

        uint16_t ecnt[256] = {0};
        float mn = 1e38f, mx = -1e38f; double tsum = 0.0;
        for (size_t i = 0; i < cnt_r; i++) {
            ecnt[(w[i] >> 7) & 0xFFU]++;
            float vf = bf2f(w[i]);
            if (vf < mn) mn = vf;
            if (vf > mx) mx = vf;
            tsum += (double)vf;
        }
        uint8_t top7[8] = {0}, rev[256]; memset(rev, 7, 256);
        for (int k = 0; k < 7; k++) {
            int b = -1;
            for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || ecnt[e] > ecnt[b])) b = e;
            top7[k] = (uint8_t)b; rev[b] = (uint8_t)k;
        }
        uint8_t* sm = tile_buf + 12;
        size_t p3_bytes = ((cnt_r + 7) / 8) * 3;
        uint8_t* p3 = sm + cnt_r;
        memset(p3, 0, p3_bytes + 4);
        uint16_t ex_i[XDB_TILE_ROWS]; uint8_t ex_e[XDB_TILE_ROWS]; uint16_t ne = 0;

        for (size_t i = 0; i < cnt_r; i += 8) {
            uint32_t p24 = 0;
            size_t lim = (i + 8 <= cnt_r) ? 8 : (cnt_r - i);
            for (size_t j = 0; j < lim; j++) {
                uint16_t u = w[i + j]; uint8_t ex = (uint8_t)((u >> 7) & 0xFFU);
                sm[i + j] = (uint8_t)(((u >> 15) << 7) | (u & 0x7FU));
                uint8_t c = rev[ex];
                if (c == 7) { ex_i[ne] = (uint16_t)(i + j); ex_e[ne] = ex; ne++; }
                p24 |= ((uint32_t)c) << (3 * j);
            }
            size_t bo = (i / 8) * 3;
            p3[bo] = p24 & 0xFF; p3[bo + 1] = (p24 >> 8) & 0xFF; p3[bo + 2] = (p24 >> 16) & 0xFF;
        }
        memcpy(tile_buf, top7, 8);
        memcpy(tile_buf + 8, &ne, 2);
        uint16_t nr16 = (uint16_t)cnt_r;
        memcpy(tile_buf + 10, &nr16, 2);
        uint8_t* ep = p3 + p3_bytes + 4; // +4 padding so 32-bit reads on p3 never overrun!
        if (ne) { memcpy(ep, ex_i, ne * 2); memcpy(ep + ne * 2, ex_e, ne); }
        uint32_t tlen = (uint32_t)((ep + ne * 3) - tile_buf);

        dir[t].offset = cur_off; dir[t].len = tlen;
        dir[t].min_val = mn; dir[t].max_val = mx; dir[t].tile_sum = tsum;
        fwrite(tile_buf, 1, tlen, f);
        cur_off += tlen;
    }
    fseek(f, dir_pos, SEEK_SET);
    fwrite(dir, sizeof(XdbTileDir), n_tiles, f);
    free(dir); free(tile_buf); fclose(f);
    return 0;
}

int xenodb_read_all_bf16(const char* path, uint16_t* out_col, size_t max_rows, size_t* out_rows) {
    int fd = open(path, O_RDONLY); if (fd < 0) return -1;
    struct stat st; fstat(fd, &st);
    const uint8_t* map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -1; }
    XdbHeader hdr; memcpy(&hdr, map, sizeof(hdr));
    if (hdr.magic != 0x31424458U || hdr.n_rows > max_rows) { munmap((void*)map, (size_t)st.st_size); close(fd); return -1; }
    *out_rows = (size_t)hdr.n_rows;
    const XdbTileDir* dir = (const XdbTileDir*)(map + sizeof(hdr));

    #pragma omp parallel for schedule(static)
    for (uint32_t t = 0; t < hdr.n_tiles; t++) {
        const uint8_t* tb = map + dir[t].offset;
        const uint8_t* top7 = tb;
        uint16_t ne, nr16; memcpy(&ne, tb + 8, 2); memcpy(&nr16, tb + 10, 2);
        const uint8_t* sm = tb + 12;
        size_t p3_bytes = ((nr16 + 7) / 8) * 3;
        const uint8_t* p3 = sm + nr16;
        uint16_t* dst = out_col + (size_t)t * XDB_TILE_ROWS;

        for (size_t i = 0; i < nr16; i += 8) {
            uint32_t p24; memcpy(&p24, p3 + (i / 8) * 3, 4);
            size_t lim = (i + 8 <= nr16) ? 8 : (nr16 - i);
            for (size_t j = 0; j < lim; j++) {
                uint8_t c = (p24 >> (3 * j)) & 7U;
                uint8_t s_m = sm[i + j];
                uint8_t ex = (c < 7) ? top7[c] : 0;
                dst[i + j] = (uint16_t)(((uint16_t)(s_m & 0x80U) << 8) | ((uint16_t)ex << 7) | (s_m & 0x7FU));
            }
        }
        if (ne) {
            const uint8_t* ei_b = (const uint8_t*)(p3 + p3_bytes + 4);
            const uint8_t* ee = ei_b + ne * 2;
            for (uint16_t e = 0; e < ne; e++) {
                uint16_t idx; memcpy(&idx, ei_b + e * 2, 2);
                uint8_t s_m = sm[idx];
                dst[idx] = (uint16_t)(((uint16_t)(s_m & 0x80U) << 8) | ((uint16_t)ee[e] << 7) | (s_m & 0x7FU));
            }
        }
    }
    munmap((void*)map, (size_t)st.st_size); close(fd);
    return 0;
}

// Persistent read-only mapping for queries. An OLAP workload runs many queries
// on the same store; re-mmapping each time re-faults every touched page, which
// dominates query time on a 2-core machine. Single-entry cache keyed by
// path+inode+size+mtime, invalidated when the file changes. Not thread-safe
// across different paths (the query's own OpenMP region runs after this lock-free
// setup). The mapping lives for the process lifetime by design.
typedef struct {
    char path[4096];
    int fd;
    const uint8_t* map;
    size_t size;
    dev_t dev;
    ino_t ino;
    long mtime_s, mtime_ns;
} XdbMapCache;
static XdbMapCache g_map = { .fd = -1 };

static const uint8_t* xdb_get_map(const char* path, size_t* out_size) {
    struct stat st;
    if (stat(path, &st) != 0) return NULL;
    if (g_map.map && g_map.size == (size_t)st.st_size && g_map.dev == st.st_dev &&
        g_map.ino == st.st_ino && g_map.mtime_s == (long)st.st_mtim.tv_sec &&
        g_map.mtime_ns == (long)st.st_mtim.tv_nsec && !strcmp(g_map.path, path)) {
        *out_size = g_map.size; return g_map.map;
    }
    if (g_map.map) { munmap((void*)g_map.map, g_map.size); close(g_map.fd); g_map.map = NULL; g_map.fd = -1; }
    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    struct stat st2; if (fstat(fd, &st2) != 0) { close(fd); return NULL; }
    const uint8_t* map = mmap(NULL, (size_t)st2.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return NULL; }
    snprintf(g_map.path, sizeof g_map.path, "%s", path);
    g_map.fd = fd; g_map.map = map; g_map.size = (size_t)st2.st_size;
    g_map.dev = st2.st_dev; g_map.ino = st2.st_ino;
    g_map.mtime_s = (long)st2.st_mtim.tv_sec; g_map.mtime_ns = (long)st2.st_mtim.tv_nsec;
    *out_size = g_map.size; return map;
}

int xenodb_query_ge(const char* path, float threshold, XenoDbStats* stats) {
    size_t msize; const uint8_t* map = xdb_get_map(path, &msize);
    if (!map) return -1;
    (void)msize;
    XdbHeader hdr; memcpy(&hdr, map, sizeof(hdr));
    const XdbTileDir* dir = (const XdbTileDir*)(map + sizeof(hdr));

    uint64_t g_cnt = 0, p_max = 0, p_min = 0, p_msk = 0;
    double g_sum = 0.0;
    uint32_t thr_u = f2u(threshold);
    uint8_t thr_neg = (thr_u >> 31) & 1U;
    uint8_t thr_exp = (uint8_t)((thr_u >> 23) & 0xFFU);

    #pragma omp parallel for reduction(+:g_cnt,g_sum,p_max,p_min,p_msk) schedule(dynamic, 64)
    for (uint32_t t = 0; t < hdr.n_tiles; t++) {
        if (dir[t].max_val < threshold) { p_max++; continue; }
        const uint8_t* tb = map + dir[t].offset;
        uint16_t ne, nr16; memcpy(&ne, tb + 8, 2); memcpy(&nr16, tb + 10, 2);
        if (dir[t].min_val >= threshold) {
            p_min++;
            g_cnt += nr16;
            g_sum += dir[t].tile_sum;
            continue;
        }
        const uint8_t* top7 = tb;
        const uint8_t* sm = tb + 12;
        size_t p3_bytes = ((nr16 + 7) / 8) * 3;
        const uint8_t* p3 = sm + nr16;

        // Check if ANY Top-7 exponent can possibly satisfy val >= threshold!
        int any_top7 = 0;
        uint8_t code_pass[8] = {0};
        if (thr_neg == 0) {
            // threshold >= 0: value must have sign==0 AND exp >= thr_exp!
            for (int k = 0; k < 7; k++) if (top7[k] >= thr_exp) { code_pass[k] = 1; any_top7 = 1; }
        } else {
            any_top7 = 1;
            for (int k = 0; k < 7; k++) code_pass[k] = 1;
        }

        if (!any_top7) {
            p_msk++;
        } else {
            for (size_t i = 0; i < nr16; i += 8) {
                uint32_t p24; memcpy(&p24, p3 + (i / 8) * 3, 4);
                size_t lim = (i + 8 <= nr16) ? 8 : (nr16 - i);
                for (size_t j = 0; j < lim; j++) {
                    uint8_t c = (p24 >> (3 * j)) & 7U;
                    if (c < 7 && code_pass[c]) {
                        uint8_t s_m = sm[i + j];
                        float vf = u2f(((uint32_t)(s_m & 0x80U) << 24) | ((uint32_t)top7[c] << 23) | ((uint32_t)(s_m & 0x7FU) << 16));
                        if (vf >= threshold) { g_cnt++; g_sum += (double)vf; }
                    }
                }
            }
        }
        if (ne) {
            const uint8_t* ei_b = (const uint8_t*)(p3 + p3_bytes + 4);
            const uint8_t* ee = ei_b + ne * 2;
            for (uint16_t e = 0; e < ne; e++) {
                uint16_t idx; memcpy(&idx, ei_b + e * 2, 2);
                uint8_t s_m = sm[idx];
                float vf = u2f(((uint32_t)(s_m & 0x80U) << 24) | ((uint32_t)ee[e] << 23) | ((uint32_t)(s_m & 0x7FU) << 16));
                if (vf >= threshold) { g_cnt++; g_sum += (double)vf; }
            }
        }
    }
    stats->count = g_cnt; stats->sum = g_sum; stats->tiles_total = hdr.n_tiles;
    stats->tiles_pruned_max = p_max; stats->tiles_fast_min = p_min; stats->tiles_mantissa_skipped = p_msk;
    return 0;
}
