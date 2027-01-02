#define _GNU_SOURCE
#include "xenodb.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define XDB_MAGIC_V2          0x32424458U /* 'XDB2' */
#define XDB_FORMAT_VERSION    2U
#define XDB_TILE_FLAG_HAS_NAN 1U
#define XDB_CRC32C_POLY       0x82F63B78U

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline float    bf2f(uint16_t b) { return u2f((uint32_t)b << 16); }

static uint32_t g_crc32c_tbl[256];
static pthread_once_t g_crc32c_once = PTHREAD_ONCE_INIT;

static void xdb_crc32c_init(void) {
    for (uint32_t i = 0; i < 256U; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(c & 1U);
            c = (c >> 1) ^ (XDB_CRC32C_POLY & mask);
        }
        g_crc32c_tbl[i] = c;
    }
}

static uint32_t xdb_crc32c_fast(const void* data, size_t len) {
    pthread_once(&g_crc32c_once, xdb_crc32c_init);
    const uint8_t* p = (const uint8_t*)data;
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++) {
        crc = g_crc32c_tbl[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
    }
    return ~crc;
}

typedef struct __attribute__((packed)) {
    uint32_t magic;      /* 'XDB2' = 0x32424458 */
    uint32_t version;    /* 2 */
    uint64_t n_rows;
    uint32_t tile_rows;
    uint32_t n_tiles;
    uint32_t dir_crc32c;
    uint32_t hdr_crc32c;
} XdbHeader;

typedef struct __attribute__((packed)) {
    uint64_t offset;
    uint32_t len;
    uint32_t flags;      /* bit 0: XDB_TILE_FLAG_HAS_NAN */
    uint32_t crc32c;
    uint32_t reserved;   /* must be 0 */
    float    min_val;
    float    max_val;
    double   tile_sum;
} XdbTileDir;

static int xdb_validate_file(const uint8_t* map, size_t msize, XdbHeader* out_hdr) {
    if (!map || msize < sizeof(XdbHeader)) return -1;
    XdbHeader hdr;
    memcpy(&hdr, map, sizeof(hdr));
    if (hdr.magic != XDB_MAGIC_V2 || hdr.version != XDB_FORMAT_VERSION) return -1;
    if (hdr.tile_rows != XDB_TILE_ROWS) return -1;
    uint32_t expect_hcrc = xdb_crc32c_fast(&hdr, offsetof(XdbHeader, hdr_crc32c));
    if (hdr.hdr_crc32c != expect_hcrc) return -1;

    uint64_t expected_tiles = hdr.n_rows ? ((hdr.n_rows - 1ULL) / hdr.tile_rows + 1ULL) : 0ULL;
    if (expected_tiles != (uint64_t)hdr.n_tiles) return -1;
    if ((size_t)hdr.n_tiles > (msize - sizeof(XdbHeader)) / sizeof(XdbTileDir)) return -1;

    size_t dir_bytes = (size_t)hdr.n_tiles * sizeof(XdbTileDir);
    size_t dir_end = sizeof(XdbHeader) + dir_bytes;
    if (dir_bytes == 0) {
        if (hdr.dir_crc32c != 0U) return -1;
    } else if (hdr.dir_crc32c != xdb_crc32c_fast(map + sizeof(XdbHeader), dir_bytes)) {
        return -1;
    }

    const uint8_t* dir_base = map + sizeof(XdbHeader);
    for (uint32_t t = 0; t < hdr.n_tiles; t++) {
        XdbTileDir d;
        memcpy(&d, dir_base + (size_t)t * sizeof(XdbTileDir), sizeof(d));
        if ((d.flags & ~XDB_TILE_FLAG_HAS_NAN) != 0U || d.reserved != 0U) return -1;
        if (isnan(d.min_val) || isnan(d.max_val) || isnan(d.tile_sum)) return -1;
        if (!(d.flags & XDB_TILE_FLAG_HAS_NAN) && d.min_val > d.max_val) return -1;
        if (d.offset < (uint64_t)dir_end || d.offset > (uint64_t)msize) return -1;
        if ((size_t)d.len > msize - (size_t)d.offset || d.len < 12U) return -1;

        const uint8_t* tb = map + (size_t)d.offset;
        if (d.crc32c != xdb_crc32c_fast(tb, d.len)) return -1;

        uint16_t ne, nr16;
        memcpy(&ne, tb + 8, 2);
        memcpy(&nr16, tb + 10, 2);
        uint64_t start = (uint64_t)t * hdr.tile_rows;
        uint64_t expect_nr = (start + hdr.tile_rows <= hdr.n_rows) ? hdr.tile_rows : (hdr.n_rows - start);
        if ((uint64_t)nr16 != expect_nr || nr16 == 0U || nr16 > XDB_TILE_ROWS) return -1;
        if (ne > nr16) return -1;

        size_t p3_bytes = ((size_t)(nr16 + 7U) / 8U) * 3U;
        size_t need_len = 12U + (size_t)nr16 + p3_bytes + 4U + (size_t)ne * 3U;
        if ((size_t)d.len != need_len) return -1;

        if (ne) {
            const uint8_t* ei_b = tb + 12U + (size_t)nr16 + p3_bytes + 4U;
            for (uint16_t e = 0; e < ne; e++) {
                uint16_t idx;
                memcpy(&idx, ei_b + (size_t)e * 2U, 2);
                if (idx >= nr16) return -1;
            }
        }
    }

    if (out_hdr) *out_hdr = hdr;
    return 0;
}

static int xdb_fsync_parent_dir(const char* path) {
    const char* slash = strrchr(path, '/');
    char dirbuf[4096];
    const char* dir = ".";
    if (slash) {
        size_t dlen = (size_t)(slash - path);
        if (dlen == 0) {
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

static int xdb_make_temp_path(const char* path, char* tmp_path, size_t cap) {
    const char* slash = strrchr(path, '/');
    int n;
    if (!slash) {
        n = snprintf(tmp_path, cap, ".xenodb.tmp.XXXXXX");
    } else if (slash == path) {
        n = snprintf(tmp_path, cap, "/.xenodb.tmp.XXXXXX");
    } else {
        int dlen = (int)(slash - path);
        n = snprintf(tmp_path, cap, "%.*s/.xenodb.tmp.XXXXXX", dlen, path);
    }
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

int xenodb_write_bf16(const char* path, const uint16_t* col, size_t n_rows) {
    if (!path || path[0] == '\0' || (!col && n_rows > 0)) return -1;
    uint64_t n_tiles64 = n_rows ? (((uint64_t)n_rows - 1ULL) / XDB_TILE_ROWS + 1ULL) : 0ULL;
    if (n_tiles64 > UINT32_MAX) return -1;
    uint32_t n_tiles = (uint32_t)n_tiles64;

    char tmp_path[4096];
    if (xdb_make_temp_path(path, tmp_path, sizeof(tmp_path)) != 0) return -1;
    int tfd = mkstemp(tmp_path);
    if (tfd < 0) return -1;

    FILE* f = fdopen(tfd, "w+b");
    if (!f) {
        close(tfd);
        unlink(tmp_path);
        return -1;
    }

    XdbTileDir* dir = NULL;
    uint8_t* tile_buf = NULL;
    int rc = -1;
    int renamed = 0;

    XdbHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = XDB_MAGIC_V2;
    hdr.version = XDB_FORMAT_VERSION;
    hdr.n_rows = (uint64_t)n_rows;
    hdr.tile_rows = XDB_TILE_ROWS;
    hdr.n_tiles = n_tiles;

    if (fwrite(&hdr, sizeof(hdr), 1, f) != 1) goto cleanup;

    if (n_tiles > 0) {
        dir = (XdbTileDir*)calloc(n_tiles, sizeof(XdbTileDir));
        tile_buf = (uint8_t*)malloc(XDB_TILE_ROWS * 4U + 4096U);
        if (!dir || !tile_buf) goto cleanup;

        long dir_pos = ftell(f);
        if (dir_pos < 0) goto cleanup;
        if (fwrite(dir, sizeof(XdbTileDir), n_tiles, f) != n_tiles) goto cleanup;

        uint64_t cur_off = (uint64_t)dir_pos + (uint64_t)n_tiles * sizeof(XdbTileDir);

        for (uint32_t t = 0; t < n_tiles; t++) {
            size_t start = (size_t)t * XDB_TILE_ROWS;
            size_t cnt_r = (start + XDB_TILE_ROWS <= n_rows) ? XDB_TILE_ROWS : (n_rows - start);
            const uint16_t* w = col + start;

            uint16_t ecnt[256] = {0};
            float mn = INFINITY, mx = -INFINITY;
            double tsum = 0.0;
            uint32_t flags = 0U;
            int has_non_nan = 0;

            for (size_t i = 0; i < cnt_r; i++) {
                ecnt[(w[i] >> 7) & 0xFFU]++;
                float vf = bf2f(w[i]);
                if (isnan(vf)) {
                    flags |= XDB_TILE_FLAG_HAS_NAN;
                } else {
                    has_non_nan = 1;
                    if (vf < mn) mn = vf;
                    if (vf > mx) mx = vf;
                    tsum += (double)vf;
                }
            }
            if (!has_non_nan) {
                mn = 0.0f;
                mx = 0.0f;
                tsum = 0.0;
            } else if (isnan(tsum)) {
                /* Mixed +inf and -inf non-NaN rows can sum to NaN; disable fast_min sum shortcut. */
                flags |= XDB_TILE_FLAG_HAS_NAN;
                tsum = 0.0;
            }

            uint8_t top7[8] = {0}, rev[256];
            memset(rev, 7, 256);
            for (int k = 0; k < 7; k++) {
                int b = -1;
                for (int e = 0; e < 256; e++)
                    if (rev[e] == 7 && (b < 0 || ecnt[e] > ecnt[b])) b = e;
                top7[k] = (uint8_t)b;
                rev[b] = (uint8_t)k;
            }

            uint8_t* sm = tile_buf + 12;
            size_t p3_bytes = ((cnt_r + 7U) / 8U) * 3U;
            uint8_t* p3 = sm + cnt_r;
            memset(p3, 0, p3_bytes + 4U);
            uint16_t ex_i[XDB_TILE_ROWS];
            uint8_t ex_e[XDB_TILE_ROWS];
            uint16_t ne = 0;

            for (size_t i = 0; i < cnt_r; i += 8U) {
                uint32_t p24 = 0;
                size_t lim = (i + 8U <= cnt_r) ? 8U : (cnt_r - i);
                for (size_t j = 0; j < lim; j++) {
                    uint16_t u = w[i + j];
                    uint8_t ex = (uint8_t)((u >> 7) & 0xFFU);
                    sm[i + j] = (uint8_t)(((u >> 15) << 7) | (u & 0x7FU));
                    uint8_t c = rev[ex];
                    if (c == 7) {
                        ex_i[ne] = (uint16_t)(i + j);
                        ex_e[ne] = ex;
                        ne++;
                    }
                    p24 |= ((uint32_t)c) << (3U * j);
                }
                size_t bo = (i / 8U) * 3U;
                p3[bo] = (uint8_t)(p24 & 0xFFU);
                p3[bo + 1] = (uint8_t)((p24 >> 8) & 0xFFU);
                p3[bo + 2] = (uint8_t)((p24 >> 16) & 0xFFU);
            }
            memcpy(tile_buf, top7, 8);
            memcpy(tile_buf + 8, &ne, 2);
            uint16_t nr16 = (uint16_t)cnt_r;
            memcpy(tile_buf + 10, &nr16, 2);
            uint8_t* ep = p3 + p3_bytes + 4U; /* +4 padding so 32-bit reads on p3 never overrun */
            if (ne) {
                memcpy(ep, ex_i, (size_t)ne * 2U);
                memcpy(ep + (size_t)ne * 2U, ex_e, ne);
            }
            uint32_t tlen = (uint32_t)((ep + (size_t)ne * 3U) - tile_buf);

            XdbTileDir entry;
            memset(&entry, 0, sizeof(entry));
            entry.offset = cur_off;
            entry.len = tlen;
            entry.flags = flags;
            entry.crc32c = xdb_crc32c_fast(tile_buf, tlen);
            entry.reserved = 0U;
            entry.min_val = mn;
            entry.max_val = mx;
            entry.tile_sum = tsum;
            memcpy(&dir[t], &entry, sizeof(entry));

            if (fwrite(tile_buf, 1, tlen, f) != tlen) goto cleanup;
            cur_off += tlen;
        }

        hdr.dir_crc32c = xdb_crc32c_fast(dir, (size_t)n_tiles * sizeof(XdbTileDir));
        hdr.hdr_crc32c = xdb_crc32c_fast(&hdr, offsetof(XdbHeader, hdr_crc32c));

        if (fseek(f, 0, SEEK_SET) != 0) goto cleanup;
        if (fwrite(&hdr, sizeof(hdr), 1, f) != 1) goto cleanup;
        if (fwrite(dir, sizeof(XdbTileDir), n_tiles, f) != n_tiles) goto cleanup;
    } else {
        hdr.dir_crc32c = 0U;
        hdr.hdr_crc32c = xdb_crc32c_fast(&hdr, offsetof(XdbHeader, hdr_crc32c));
        if (fseek(f, 0, SEEK_SET) != 0) goto cleanup;
        if (fwrite(&hdr, sizeof(hdr), 1, f) != 1) goto cleanup;
    }

    if (fflush(f) != 0) goto cleanup;
    if (fsync(fileno(f)) != 0) goto cleanup;
    if (fclose(f) != 0) { f = NULL; goto cleanup; }
    f = NULL;
    if (rename(tmp_path, path) != 0) goto cleanup;
    renamed = 1;
    if (xdb_fsync_parent_dir(path) != 0) goto cleanup;
    rc = 0;

cleanup:
    if (f) fclose(f);
    if (!renamed) unlink(tmp_path);
    free(dir);
    free(tile_buf);
    return rc;
}

int xenodb_read_all_bf16(const char* path, uint16_t* out_col, size_t max_rows, size_t* out_rows) {
    if (!path || !out_rows || (!out_col && max_rows > 0)) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(XdbHeader)) {
        close(fd);
        return -1;
    }
    size_t msize = (size_t)st.st_size;
    uint8_t* map = (uint8_t*)mmap(NULL, msize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -1; }

    XdbHeader hdr;
    if (xdb_validate_file(map, msize, &hdr) != 0 || hdr.n_rows > (uint64_t)max_rows) {
        munmap(map, msize);
        close(fd);
        return -1;
    }

    const uint8_t* dir_base = map + sizeof(XdbHeader);
    int err = 0;

    #pragma omp parallel for schedule(static)
    for (uint32_t t = 0; t < hdr.n_tiles; t++) {
        XdbTileDir d;
        memcpy(&d, dir_base + (size_t)t * sizeof(XdbTileDir), sizeof(d));
        const uint8_t* tb = map + (size_t)d.offset;
        const uint8_t* top7 = tb;
        uint16_t ne, nr16;
        memcpy(&ne, tb + 8, 2);
        memcpy(&nr16, tb + 10, 2);
        const uint8_t* sm = tb + 12;
        size_t p3_bytes = ((size_t)(nr16 + 7U) / 8U) * 3U;
        const uint8_t* p3 = sm + nr16;
        uint16_t* dst = out_col + (size_t)t * XDB_TILE_ROWS;

        for (size_t i = 0; i < nr16; i += 8U) {
            uint32_t p24;
            memcpy(&p24, p3 + (i / 8U) * 3U, 4);
            size_t lim = (i + 8U <= nr16) ? 8U : (nr16 - i);
            for (size_t j = 0; j < lim; j++) {
                uint8_t c = (uint8_t)((p24 >> (3U * j)) & 7U);
                uint8_t s_m = sm[i + j];
                uint8_t ex = (c < 7U) ? top7[c] : 0U;
                dst[i + j] = (uint16_t)(((uint16_t)(s_m & 0x80U) << 8) | ((uint16_t)ex << 7) | (s_m & 0x7FU));
            }
        }
        if (ne) {
            const uint8_t* ei_b = p3 + p3_bytes + 4U;
            const uint8_t* ee = ei_b + (size_t)ne * 2U;
            for (uint16_t e = 0; e < ne; e++) {
                uint16_t idx;
                memcpy(&idx, ei_b + (size_t)e * 2U, 2);
                if (idx >= nr16) {
                    #pragma omp atomic write
                    err = 1;
                    break;
                }
                uint8_t s_m = sm[idx];
                dst[idx] = (uint16_t)(((uint16_t)(s_m & 0x80U) << 8) | ((uint16_t)ee[e] << 7) | (s_m & 0x7FU));
            }
        }
    }

    munmap(map, msize);
    close(fd);
    if (err) return -1;
    *out_rows = (size_t)hdr.n_rows;
    return 0;
}

/* Thread-safe refcounted read-only mapping cache protected by pthread_rwlock_t. */
typedef struct {
    char path[4096];
    int fd;
    uint8_t* map;
    size_t size;
    dev_t dev;
    ino_t ino;
    long mtime_s, mtime_ns;
    long ctime_s, ctime_ns;
    XdbHeader hdr;
    size_t refcount;
} XdbMapRef;

static pthread_rwlock_t g_map_lock = PTHREAD_RWLOCK_INITIALIZER;
static XdbMapRef* g_map = NULL;

static void xdb_map_release(XdbMapRef* r) {
    if (!r) return;
    if (__atomic_sub_fetch(&r->refcount, 1, __ATOMIC_ACQ_REL) == 0) {
        if (r->map && r->map != MAP_FAILED) munmap(r->map, r->size);
        if (r->fd >= 0) close(r->fd);
        free(r);
    }
}

__attribute__((destructor))
static void xdb_map_cache_cleanup(void) {
    pthread_rwlock_wrlock(&g_map_lock);
    XdbMapRef* old = g_map;
    g_map = NULL;
    pthread_rwlock_unlock(&g_map_lock);
    xdb_map_release(old);
}

static int xdb_map_matches(const XdbMapRef* r, const char* path, const struct stat* st) {
    return r && r->map && r->size == (size_t)st->st_size &&
           r->dev == st->st_dev && r->ino == st->st_ino &&
           r->mtime_s == (long)st->st_mtim.tv_sec &&
           r->mtime_ns == (long)st->st_mtim.tv_nsec &&
           r->ctime_s == (long)st->st_ctim.tv_sec &&
           r->ctime_ns == (long)st->st_ctim.tv_nsec &&
           strcmp(r->path, path) == 0;
}

static XdbMapRef* xdb_acquire_map(const char* path) {
    if (!path || strlen(path) >= 4096U) return NULL;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(XdbHeader)) {
        return NULL;
    }

    pthread_rwlock_rdlock(&g_map_lock);
    if (xdb_map_matches(g_map, path, &st)) {
        XdbMapRef* hit = g_map;
        __atomic_add_fetch(&hit->refcount, 1, __ATOMIC_RELAXED);
        pthread_rwlock_unlock(&g_map_lock);
        return hit;
    }
    pthread_rwlock_unlock(&g_map_lock);

    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st2;
    if (fstat(fd, &st2) != 0 || !S_ISREG(st2.st_mode) || st2.st_size < (off_t)sizeof(XdbHeader)) {
        close(fd);
        return NULL;
    }
    size_t msize = (size_t)st2.st_size;
    uint8_t* map = (uint8_t*)mmap(NULL, msize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return NULL; }

    XdbHeader hdr;
    if (xdb_validate_file(map, msize, &hdr) != 0) {
        munmap(map, msize);
        close(fd);
        return NULL;
    }

    XdbMapRef* nr = (XdbMapRef*)calloc(1, sizeof(XdbMapRef));
    if (!nr) {
        munmap(map, msize);
        close(fd);
        return NULL;
    }
    snprintf(nr->path, sizeof(nr->path), "%s", path);
    nr->fd = fd;
    nr->map = map;
    nr->size = msize;
    nr->dev = st2.st_dev;
    nr->ino = st2.st_ino;
    nr->mtime_s = (long)st2.st_mtim.tv_sec;
    nr->mtime_ns = (long)st2.st_mtim.tv_nsec;
    nr->ctime_s = (long)st2.st_ctim.tv_sec;
    nr->ctime_ns = (long)st2.st_ctim.tv_nsec;
    nr->hdr = hdr;
    nr->refcount = 2; /* 1 for g_map, 1 for caller */

    pthread_rwlock_wrlock(&g_map_lock);
    XdbMapRef* old = g_map;
    g_map = nr;
    pthread_rwlock_unlock(&g_map_lock);
    xdb_map_release(old);
    return nr;
}

int xenodb_query_ge(const char* path, float threshold, XenoDbStats* stats) {
    if (!path || !stats) return -1;
    XdbMapRef* mr = xdb_acquire_map(path);
    if (!mr) return -1;

    const uint8_t* map = mr->map;
    const XdbHeader hdr = mr->hdr;
    const uint8_t* dir_base = map + sizeof(XdbHeader);

    if (hdr.n_tiles == 0U || isnan(threshold)) {
        memset(stats, 0, sizeof(*stats));
        stats->tiles_total = hdr.n_tiles;
        xdb_map_release(mr);
        return 0;
    }

    uint64_t g_cnt = 0, p_max = 0, p_min = 0, p_msk = 0;
    double g_sum = 0.0;
    uint32_t thr_u = f2u(threshold);
    uint8_t thr_neg = (uint8_t)((thr_u >> 31) & 1U);
    uint8_t thr_exp = (uint8_t)((thr_u >> 23) & 0xFFU);

    #pragma omp parallel for reduction(+:g_cnt,g_sum,p_max,p_min,p_msk) schedule(dynamic, 64)
    for (uint32_t t = 0; t < hdr.n_tiles; t++) {
        XdbTileDir d;
        memcpy(&d, dir_base + (size_t)t * sizeof(XdbTileDir), sizeof(d));
        int has_nan = (d.flags & XDB_TILE_FLAG_HAS_NAN) != 0U;

        if (!has_nan && d.max_val < threshold) { p_max++; continue; }
        const uint8_t* tb = map + (size_t)d.offset;
        uint16_t ne, nr16;
        memcpy(&ne, tb + 8, 2);
        memcpy(&nr16, tb + 10, 2);
        if (!has_nan && d.min_val >= threshold) {
            p_min++;
            g_cnt += nr16;
            g_sum += d.tile_sum;
            continue;
        }
        const uint8_t* top7 = tb;
        const uint8_t* sm = tb + 12;
        size_t p3_bytes = ((size_t)(nr16 + 7U) / 8U) * 3U;
        const uint8_t* p3 = sm + nr16;

        int any_top7 = 0;
        uint8_t code_pass[8] = {0};
        if (thr_neg == 0U) {
            for (int k = 0; k < 7; k++) {
                if (top7[k] >= thr_exp) {
                    code_pass[k] = 1;
                    any_top7 = 1;
                }
            }
        } else {
            any_top7 = 1;
            for (int k = 0; k < 7; k++) code_pass[k] = 1;
        }

        if (!any_top7) {
            p_msk++;
        } else {
            for (size_t i = 0; i < nr16; i += 8U) {
                uint32_t p24;
                memcpy(&p24, p3 + (i / 8U) * 3U, 4);
                size_t lim = (i + 8U <= nr16) ? 8U : (nr16 - i);
                for (size_t j = 0; j < lim; j++) {
                    uint8_t c = (uint8_t)((p24 >> (3U * j)) & 7U);
                    if (c < 7U && code_pass[c]) {
                        uint8_t s_m = sm[i + j];
                        float vf = u2f(((uint32_t)(s_m & 0x80U) << 24) |
                                       ((uint32_t)top7[c] << 23) |
                                       ((uint32_t)(s_m & 0x7FU) << 16));
                        if (vf >= threshold) { g_cnt++; g_sum += (double)vf; }
                    }
                }
            }
        }
        if (ne) {
            const uint8_t* ei_b = p3 + p3_bytes + 4U;
            const uint8_t* ee = ei_b + (size_t)ne * 2U;
            for (uint16_t e = 0; e < ne; e++) {
                uint16_t idx;
                memcpy(&idx, ei_b + (size_t)e * 2U, 2);
                if (idx >= nr16) continue;
                uint8_t s_m = sm[idx];
                float vf = u2f(((uint32_t)(s_m & 0x80U) << 24) |
                               ((uint32_t)ee[e] << 23) |
                               ((uint32_t)(s_m & 0x7FU) << 16));
                if (vf >= threshold) { g_cnt++; g_sum += (double)vf; }
            }
        }
    }

    stats->count = g_cnt;
    stats->sum = g_sum;
    stats->tiles_total = hdr.n_tiles;
    stats->tiles_pruned_max = p_max;
    stats->tiles_fast_min = p_min;
    stats->tiles_mantissa_skipped = p_msk;
    xdb_map_release(mr);
    return 0;
}
