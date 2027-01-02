#define _GNU_SOURCE
#include "xenodb.h"
#include "xenodb_omega.h"
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define XDB_MAGIC_V2          0x32424458U
#define XDB_FORMAT_VERSION    2U
#define XDB_TILE_FLAG_HAS_NAN 1U

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint64_t n_rows;
    uint32_t tile_rows;
    uint32_t n_tiles;
    uint32_t dir_crc32c;
    uint32_t hdr_crc32c;
} TestHdr;

typedef struct __attribute__((packed)) {
    uint64_t offset;
    uint32_t len;
    uint32_t flags;
    uint32_t crc32c;
    uint32_t reserved;
    float    min_val;
    float    max_val;
    double   tile_sum;
} TestDir;

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) { return (uint16_t)(f2u(f) >> 16); }
static inline float    bf2f(uint16_t b) { return u2f((uint32_t)b << 16); }

static int write_buf(const char* path, const uint8_t* buf, size_t len) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = len ? fwrite(buf, 1, len, f) : 0;
    int ok = (w == len) && (fclose(f) == 0);
    return ok ? 0 : -1;
}

static uint8_t* read_all_bytes(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz + 1U);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

typedef struct {
    const char* path_a;
    const char* path_b;
    uint64_t expect_a;
    uint64_t expect_b;
    int tid;
    int err;
} ReaderArgs;

static void* reader_worker(void* arg) {
    ReaderArgs* ra = (ReaderArgs*)arg;
    for (int i = 0; i < 64; i++) {
        const char* p = ((i + ra->tid) & 1) ? ra->path_b : ra->path_a;
        uint64_t exp = ((i + ra->tid) & 1) ? ra->expect_b : ra->expect_a;
        XenoDbStats st;
        if (xenodb_query_ge(p, 50.0f, &st) != 0 || st.count != exp || isnan(st.sum)) {
            ra->err = 1;
            return NULL;
        }
    }
    return NULL;
}

static int fail_count = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "[FAIL] %s\n", (msg)); fail_count++; } \
} while (0)

int main(void) {
    char p_good[128], p_bad[128], p_nan[128], p_a[128], p_b[128];
    int pid = (int)getpid();
    snprintf(p_good, sizeof p_good, "/tmp/xenodb_test_good_%d.xdb", pid);
    snprintf(p_bad, sizeof p_bad, "/tmp/xenodb_test_bad_%d.xdb", pid);
    snprintf(p_nan, sizeof p_nan, "/tmp/xenodb_test_nan_%d.xdb", pid);
    snprintf(p_a, sizeof p_a, "/tmp/xenodb_test_a_%d.xdb", pid);
    snprintf(p_b, sizeof p_b, "/tmp/xenodb_test_b_%d.xdb", pid);

    /* 1. NULL and empty/tail edge cases */
    XenoDbStats st;
    size_t out_n = 0;
    CHECK(xenodb_write_bf16(NULL, NULL, 0) != 0, "write NULL path");
    CHECK(xenodb_write_bf16(p_good, NULL, 10) != 0, "write NULL col with n_rows>0");
    CHECK(xenodb_read_all_bf16(NULL, NULL, 0, &out_n) != 0, "read NULL path");
    CHECK(xenodb_read_all_bf16(p_good, NULL, 0, NULL) != 0, "read NULL out_rows");
    CHECK(xenodb_query_ge(NULL, 1.0f, &st) != 0, "query NULL path");
    CHECK(xenodb_query_ge(p_good, 1.0f, NULL) != 0, "query NULL stats");

    CHECK(xenodb_write_bf16(p_good, NULL, 0) == 0, "write n_rows=0");
    CHECK(xenodb_read_all_bf16(p_good, NULL, 0, &out_n) == 0 && out_n == 0, "read n_rows=0");
    CHECK(xenodb_query_ge(p_good, 0.0f, &st) == 0 && st.count == 0 && st.tiles_total == 0, "query n_rows=0");

    /* 2. Valid 2-tile file with tail (4099 rows: tile 0 all < 50, tile 1 has >= 50) */
    const size_t N = 4099;
    uint16_t* col = (uint16_t*)malloc(N * sizeof(uint16_t));
    uint16_t* rec = (uint16_t*)malloc(N * sizeof(uint16_t));
    CHECK(col && rec, "alloc test arrays");
    if (!col || !rec) { free(col); free(rec); return 1; }
    for (size_t i = 0; i < N; i++) {
        float v = (i < XDB_TILE_ROWS) ? 5.0f : (100.0f + (float)(i - XDB_TILE_ROWS));
        col[i] = f2bf(v);
    }
    CHECK(xenodb_write_bf16(p_good, col, N) == 0, "write valid 2-tile file");
    CHECK(xenodb_read_all_bf16(p_good, rec, N, &out_n) == 0 && out_n == N && memcmp(col, rec, N * 2) == 0,
          "read roundtrip tail");
    CHECK(xenodb_query_ge(p_good, 50.0f, &st) == 0 && st.count == 3 && st.tiles_pruned_max == 1,
          "query valid tail");

    /* 3. Truncations at key boundaries */
    size_t raw_len = 0;
    uint8_t* raw = read_all_bytes(p_good, &raw_len);
    CHECK(raw != NULL && raw_len > sizeof(TestHdr) + 2 * sizeof(TestDir) + 16, "read raw file");
    if (raw) {
        size_t truncs[] = {0, 1, sizeof(TestHdr) - 1, sizeof(TestHdr), sizeof(TestHdr) + 10,
                           sizeof(TestHdr) + 2 * sizeof(TestDir), raw_len - 1};
        for (size_t k = 0; k < sizeof(truncs) / sizeof(truncs[0]); k++) {
            CHECK(write_buf(p_bad, raw, truncs[k]) == 0, "write trunc file");
            CHECK(xenodb_read_all_bf16(p_bad, rec, N, &out_n) != 0, "read rejects truncation");
            CHECK(xenodb_query_ge(p_bad, 50.0f, &st) != 0, "query rejects truncation");
        }

        /* 4. Magic flip, version flip, header CRC flip, dir CRC flip, tile payload bit-flip (incl. pruned tile 0!) */
        uint8_t* tmp = (uint8_t*)malloc(raw_len);
        CHECK(tmp != NULL, "alloc corrupt buf");
        if (tmp) {
            memcpy(tmp, raw, raw_len); tmp[0] ^= 0x01;
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_read_all_bf16(p_bad, rec, N, &out_n) != 0 && xenodb_query_ge(p_bad, 50.0f, &st) != 0,
                  "rejects bad magic");

            memcpy(tmp, raw, raw_len); tmp[4] ^= 0x01;
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_read_all_bf16(p_bad, rec, N, &out_n) != 0 && xenodb_query_ge(p_bad, 50.0f, &st) != 0,
                  "rejects bad version");

            memcpy(tmp, raw, raw_len); tmp[sizeof(TestHdr) - 1] ^= 0x80;
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_query_ge(p_bad, 50.0f, &st) != 0, "rejects bad hdr crc");

            memcpy(tmp, raw, raw_len); tmp[sizeof(TestHdr) + 12] ^= 0x04;
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_query_ge(p_bad, 50.0f, &st) != 0, "rejects bad dir crc");

            /* Flip 1 bit inside tile 0 payload (tile 0 is normally pruned by max_val < 50!) */
            TestDir d0;
            memcpy(&d0, raw + sizeof(TestHdr), sizeof(d0));
            memcpy(tmp, raw, raw_len);
            tmp[d0.offset + 12] ^= 0x01;
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_read_all_bf16(p_bad, rec, N, &out_n) != 0 && xenodb_query_ge(p_bad, 50.0f, &st) != 0,
                  "rejects 1-bit flip in pruned tile");

            /* 5. Forged OOB offset with recomputed CRCs */
            memcpy(tmp, raw, raw_len);
            TestHdr h; TestDir d;
            memcpy(&h, tmp, sizeof(h));
            memcpy(&d, tmp + sizeof(TestHdr), sizeof(d));
            d.offset = raw_len + 1024;
            memcpy(tmp + sizeof(TestHdr), &d, sizeof(d));
            h.dir_crc32c = xdb_crc32c(tmp + sizeof(TestHdr), h.n_tiles * sizeof(TestDir));
            h.hdr_crc32c = xdb_crc32c(&h, offsetof(TestHdr, hdr_crc32c));
            memcpy(tmp, &h, sizeof(h));
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_read_all_bf16(p_bad, rec, N, &out_n) != 0 && xenodb_query_ge(p_bad, 50.0f, &st) != 0,
                  "rejects forged OOB tile offset");

            /* 6. Forged overflow len with recomputed CRCs */
            memcpy(tmp, raw, raw_len);
            memcpy(&h, tmp, sizeof(h));
            memcpy(&d, tmp + sizeof(TestHdr), sizeof(d));
            d.len = 0xFFFFFFFFU;
            memcpy(tmp + sizeof(TestHdr), &d, sizeof(d));
            h.dir_crc32c = xdb_crc32c(tmp + sizeof(TestHdr), h.n_tiles * sizeof(TestDir));
            h.hdr_crc32c = xdb_crc32c(&h, offsetof(TestHdr, hdr_crc32c));
            memcpy(tmp, &h, sizeof(h));
            write_buf(p_bad, tmp, raw_len);
            CHECK(xenodb_read_all_bf16(p_bad, rec, N, &out_n) != 0 && xenodb_query_ge(p_bad, 50.0f, &st) != 0,
                  "rejects forged UINT32_MAX len");

            /* 7. Forged out-of-range exception index (idx >= nr16) with recomputed CRCs */
            uint16_t* ex_col = (uint16_t*)malloc(16 * sizeof(uint16_t));
            if (ex_col) {
                for (int i = 0; i < 16; i++) ex_col[i] = (uint16_t)((uint16_t)(i + 1) << 7);
                if (xenodb_write_bf16(p_bad, ex_col, 16) == 0) {
                    size_t ex_len = 0;
                    uint8_t* ex_raw = read_all_bytes(p_bad, &ex_len);
                    if (ex_raw) {
                        memcpy(&h, ex_raw, sizeof(h));
                        memcpy(&d, ex_raw + sizeof(TestHdr), sizeof(d));
                        uint16_t bad_idx = 20;
                        size_t p3_b = ((16U + 7U) / 8U) * 3U;
                        memcpy(ex_raw + d.offset + 12U + 16U + p3_b + 4U, &bad_idx, 2);
                        d.crc32c = xdb_crc32c(ex_raw + d.offset, d.len);
                        memcpy(ex_raw + sizeof(TestHdr), &d, sizeof(d));
                        h.dir_crc32c = xdb_crc32c(ex_raw + sizeof(TestHdr), h.n_tiles * sizeof(TestDir));
                        h.hdr_crc32c = xdb_crc32c(&h, offsetof(TestHdr, hdr_crc32c));
                        memcpy(ex_raw, &h, sizeof(h));
                        write_buf(p_bad, ex_raw, ex_len);
                        uint16_t ex_out[16];
                        CHECK(xenodb_read_all_bf16(p_bad, ex_out, 16, &out_n) != 0 &&
                              xenodb_query_ge(p_bad, 0.0f, &st) != 0,
                              "rejects forged exception idx >= nr16");
                        free(ex_raw);
                    }
                }
                free(ex_col);
            }
            free(tmp);
        }
        free(raw);
    }

    /* 8. NaN-only tile, mixed NaN + values tile, infinities, and NaN threshold */
    const size_t NN = XDB_TILE_ROWS * 3;
    uint16_t* ncol = (uint16_t*)malloc(NN * sizeof(uint16_t));
    uint16_t* nrec = (uint16_t*)malloc(NN * sizeof(uint16_t));
    CHECK(ncol && nrec, "alloc nan arrays");
    if (ncol && nrec) {
        const uint16_t bf_nan = 0x7FC0U; /* qNaN in BF16 */
        /* Tile 0: all NaN */
        for (size_t i = 0; i < XDB_TILE_ROWS; i++) ncol[i] = bf_nan;
        /* Tile 1: 4095 values == 100.0 + 1 NaN */
        for (size_t i = 0; i < XDB_TILE_ROWS; i++) ncol[XDB_TILE_ROWS + i] = f2bf(100.0f);
        ncol[XDB_TILE_ROWS + 77] = bf_nan;
        /* Tile 2: +inf, -inf, +inf (sum = NaN edge case) and 1.0 */
        for (size_t i = 0; i < XDB_TILE_ROWS; i++) ncol[2 * XDB_TILE_ROWS + i] = f2bf(1.0f);
        ncol[2 * XDB_TILE_ROWS + 0] = f2bf(INFINITY);
        ncol[2 * XDB_TILE_ROWS + 1] = f2bf(-INFINITY);
        ncol[2 * XDB_TILE_ROWS + 2] = f2bf(INFINITY);

        CHECK(xenodb_write_bf16(p_nan, ncol, NN) == 0, "write nan/inf file");
        CHECK(xenodb_read_all_bf16(p_nan, nrec, NN, &out_n) == 0 && out_n == NN &&
              memcmp(ncol, nrec, NN * 2) == 0, "roundtrip nan/inf bit-exact");

        /* Threshold -1000.0: tile 0 (all-NaN) must NOT fast_min count 4096 rows! */
        CHECK(xenodb_query_ge(p_nan, 50.0f, &st) == 0 && st.count == 4097 && st.tiles_fast_min == 0,
              "query>=50 skips NaNs without fast_min corruption");
        CHECK(xenodb_query_ge(p_nan, -1000.0f, &st) == 0 && st.count == 8190 && st.tiles_fast_min == 0,
              "query>=-1000 does not count all-NaN tile via fast_min");
        CHECK(xenodb_query_ge(p_nan, NAN, &st) == 0 && st.count == 0 && st.sum == 0.0,
              "query>=NaN returns 0");
        /* Confirm all-NaN tile alone does not get pruned or counted */
        CHECK(xenodb_write_bf16(p_nan, ncol, XDB_TILE_ROWS) == 0, "write all-NaN single tile");
        CHECK(xenodb_query_ge(p_nan, -1.0f, &st) == 0 && st.count == 0 && st.sum == 0.0 &&
              st.tiles_pruned_max == 0 && st.tiles_fast_min == 0,
              "all-NaN tile neither pruned nor fast_min'd");
        free(ncol);
        free(nrec);
    }

    /* 9. 8 concurrent reader threads hammering 2 distinct paths */
    const size_t NC = XDB_TILE_ROWS * 4;
    uint16_t* ca = (uint16_t*)malloc(NC * 2);
    uint16_t* cb = (uint16_t*)malloc(NC * 2);
    if (ca && cb) {
        for (size_t i = 0; i < NC; i++) {
            ca[i] = f2bf((i < 1000) ? 100.0f : 1.0f);
            cb[i] = f2bf((i < 5000) ? 80.0f : 2.0f);
        }
        CHECK(xenodb_write_bf16(p_a, ca, NC) == 0 && xenodb_write_bf16(p_b, cb, NC) == 0,
              "write concurrent test files");
        pthread_t th[8];
        ReaderArgs args[8];
        for (int t = 0; t < 8; t++) {
            args[t].path_a = p_a;
            args[t].path_b = p_b;
            args[t].expect_a = 1000;
            args[t].expect_b = 5000;
            args[t].tid = t;
            args[t].err = 0;
            CHECK(pthread_create(&th[t], NULL, reader_worker, &args[t]) == 0, "pthread_create");
        }
        for (int t = 0; t < 8; t++) {
            pthread_join(th[t], NULL);
            CHECK(args[t].err == 0, "concurrent reader saw valid exact count");
        }
        free(ca);
        free(cb);
    }

    free(col);
    free(rec);
    unlink(p_good);
    unlink(p_bad);
    unlink(p_nan);
    unlink(p_a);
    unlink(p_b);

    if (fail_count) {
        fprintf(stderr, "test_xenodb_corrupt: %d FAILURES\n", fail_count);
        return 1;
    }
    printf("test_xenodb_corrupt: ALL PASS (trunc/magic/crc/oob/idx/nan/inf/8-thread)\n");
    return 0;
}
