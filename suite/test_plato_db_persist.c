/*
 * Crash-recovery, corruption, atomic persistence, CRC32C WAL, and concurrent
 * mmap/writer isolation tests for .platodb (plato_db.h) and .xenodb (xenodb.c).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "plato_db.h"
#include "xenodb.h"

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,      \
                    (msg), #cond);                                            \
            return 1;                                                         \
        }                                                                     \
    } while (0)

static void fill_trace(float out[PLATO_DIM], float base_val) {
    for (int d = 0; d < PLATO_DIM; d++) {
        out[d] = base_val + 0.01f * (float)d;
    }
}

static int write_raw(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int rc = plato_db_write_all(fd, buf, len);
    if (close(fd) != 0) rc = -1;
    return rc;
}

static uint8_t *read_raw(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz ? sz : 1u);
    if (!buf) {
        close(fd);
        return NULL;
    }
    if (sz > 0u) {
        ssize_t got = plato_db_read_some(fd, buf, sz);
        if (got != (ssize_t)sz) {
            free(buf);
            close(fd);
            return NULL;
        }
    }
    close(fd);
    *out_len = sz;
    return buf;
}

typedef struct {
    const char *path;
    volatile int stop;
    int err;
    int reads;
} MmapReaderArgs;

static void *platodb_reader_thread(void *arg) {
    MmapReaderArgs *ra = (MmapReaderArgs *)arg;
    while (!__atomic_load_n(&ra->stop, __ATOMIC_ACQUIRE)) {
        PlatoDB db;
        memset(&db, 0, sizeof(db));
        if (plato_db_open_mmap(ra->path, &db, NULL) != 0) {
            ra->err = 1;
            return NULL;
        }
        if (db.n_traces != 128u || (((uintptr_t)db.traces) & 63u) != 0u) {
            plato_db_free(&db);
            ra->err = 2;
            return NULL;
        }
        if (plato_db_verify_crc(&db) != 0u) {
            plato_db_free(&db);
            ra->err = 3;
            return NULL;
        }
        /* Must see a complete snapshot: either all traces base=1.0f or all base=7.0f. */
        float v0 = db.traces[0];
        if (v0 != 1.0f && v0 != 7.0f) {
            plato_db_free(&db);
            ra->err = 4;
            return NULL;
        }
        for (size_t i = 0u; i < db.n_traces; i++) {
            if (db.traces[i * PLATO_DIM] != v0) {
                plato_db_free(&db);
                ra->err = 5;
                return NULL;
            }
        }
        plato_db_free(&db);
        ra->reads++;
    }
    return NULL;
}

typedef struct {
    const char *path;
    uint64_t exp_a;
    uint64_t exp_b;
    volatile int stop;
    int err;
    int queries;
} XdbReaderArgs;

static void *xenodb_reader_thread(void *arg) {
    XdbReaderArgs *ra = (XdbReaderArgs *)arg;
    while (!__atomic_load_n(&ra->stop, __ATOMIC_ACQUIRE)) {
        XenoDbStats st;
        if (xenodb_query_ge(ra->path, 50.0f, &st) != 0) {
            ra->err = 1;
            return NULL;
        }
        if (st.count != ra->exp_a && st.count != ra->exp_b) {
            ra->err = 2;
            return NULL;
        }
        ra->queries++;
    }
    return NULL;
}

static uint32_t f2u_local(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

int main(void) {
    char p_db[256], p_wal[264], p_lock[264], p_bad[256], p_xdb[256];
    int pid = (int)getpid();
    snprintf(p_db, sizeof(p_db), "/tmp/platodb_test_%d.platodb", pid);
    snprintf(p_wal, sizeof(p_wal), "%s.wal", p_db);
    snprintf(p_lock, sizeof(p_lock), "%s.lock", p_db);
    snprintf(p_bad, sizeof(p_bad), "/tmp/platodb_bad_%d.platodb", pid);
    snprintf(p_xdb, sizeof(p_xdb), "/tmp/xenodb_atomic_%d.xenodb", pid);

    unlink(p_db);
    unlink(p_wal);
    unlink(p_lock);
    unlink(p_bad);
    unlink(p_xdb);

    /* 1. Incremental CRC32C parity against xdb_crc32c */
    const char *msg = "XENO-PLATO-DB atomic persistence & CRC32C WAL check";
    size_t mlen = strlen(msg);
    uint32_t inc = 0xFFFFFFFFu;
    inc = plato_crc32c_update(inc, msg, 13u);
    inc = plato_crc32c_update(inc, msg + 13u, mlen - 13u);
    CHECK((~inc) == xdb_crc32c(msg, mlen), "incremental CRC32C matches xdb_crc32c");
    CHECK(plato_crc32c(msg, mlen) == xdb_crc32c(msg, mlen), "plato_crc32c matches xdb_crc32c");
    printf("[PASS] 1. Incremental CRC32C parity\n");

    /* 2. Negative/overflow guards + atomic save + 64-byte aligned zero-copy mmap load */
    const size_t N = 130u; /* 3 tiles: 64 + 64 + 2 */
    float *traces = (float *)malloc(N * PLATO_DIM * sizeof(float));
    CHECK(traces != NULL, "malloc traces");
    for (size_t i = 0u; i < N; i++) fill_trace(traces + i * PLATO_DIM, (float)(i + 1u));

    PlatoDB db, loaded;
    memset(&db, 0, sizeof(db));
    memset(&loaded, 0, sizeof(loaded));
    CHECK(plato_db_build(traces, (size_t)-1 / 4u, 0, &db) == -1, "reject mul overflow in build");
    CHECK(plato_db_save_atomic(NULL, p_db) == -1, "reject NULL db save");
    CHECK(plato_db_save_atomic(&db, NULL) == -1, "reject NULL path save");
    CHECK(plato_db_open_mmap("/tmp/does_not_exist_platodb_xyz.platodb", &loaded, NULL) == -1,
          "reject missing file");
    CHECK(plato_db_wal_append(p_db, 99u, 1u, 0u, traces) == -1, "reject bad WAL op");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 0u, 0u, traces) == -1,
          "reject WAL seq==0");

    CHECK(plato_db_build(traces, N, 0, &db) == 0, "plato_db_build");
    CHECK(plato_db_save_atomic(&db, p_db) == 0, "plato_db_save_atomic");
    uint64_t wseq = 999u;
    CHECK(plato_db_open_mmap(p_db, &loaded, &wseq) == 0, "plato_db_open_mmap");
    CHECK(wseq == 0u, "initial wal_seq == 0");
    CHECK(loaded.n_traces == N && loaded.n_tiles == 3u, "loaded geometry");
    CHECK((((uintptr_t)loaded.traces) & 63u) == 0u, "traces section 64-byte aligned");
    CHECK(loaded.mmap_base != NULL && loaded.unmap_fn != NULL, "backed by mmap");
    CHECK(memcmp(loaded.traces, traces, N * PLATO_DIM * sizeof(float)) == 0, "exact round-trip");
    CHECK(plato_db_verify_crc(&loaded) == 0u, "mmap CRC32C clean");
    float q[PLATO_DIM];
    fill_trace(q, 130.0f);
    size_t top_i = 0u;
    float top_s = 0.0f;
    PlatoStats qs = {0, 0, 0, 0};
    CHECK(plato_db_query_topk(&loaded, q, 1u, &top_i, &top_s, &qs) == 0 && top_i == 129u,
          "mmap Top-1 exact");
    plato_db_free(&loaded);
    printf("[PASS] 2. Atomic .platodb save + 64B-aligned zero-copy mmap load\n");

    /* 3. Corruption rejection on .platodb */
    size_t raw_len = 0u;
    uint8_t *raw = read_raw(p_db, &raw_len);
    CHECK(raw != NULL && raw_len > sizeof(PlatoDbFileHeader) + 3u * sizeof(PlatoDbDiskTile),
          "read raw platodb");
    uint8_t *corrupt = (uint8_t *)malloc(raw_len + 1u);
    CHECK(corrupt != NULL, "malloc corrupt");

    /* Truncation & trailing byte */
    CHECK(write_raw(p_bad, raw, 0u) == 0 && plato_db_open_mmap(p_bad, &loaded, NULL) == -1,
          "reject empty file");
    CHECK(write_raw(p_bad, raw, 63u) == 0 && plato_db_open_mmap(p_bad, &loaded, NULL) == -1,
          "reject truncated hdr");
    CHECK(write_raw(p_bad, raw, raw_len - 1u) == 0 && plato_db_open_mmap(p_bad, &loaded, NULL) == -1,
          "reject truncated payload");
    memcpy(corrupt, raw, raw_len);
    corrupt[raw_len] = 0xAAu;
    CHECK(write_raw(p_bad, corrupt, raw_len + 1u) == 0 && plato_db_open_mmap(p_bad, &loaded, NULL) == -1,
          "reject trailing byte");

    /* Bad magic, version, header CRC, payload CRC, and 1-bit flip inside traces */
    size_t flips[] = {0u, 8u, 60u, 56u, raw_len - 5u};
    for (size_t k = 0u; k < sizeof(flips) / sizeof(flips[0]); k++) {
        memcpy(corrupt, raw, raw_len);
        corrupt[flips[k]] ^= 0x01u;
        CHECK(write_raw(p_bad, corrupt, raw_len) == 0, "write flipped file");
        CHECK(plato_db_open_mmap(p_bad, &loaded, NULL) == -1, "reject 1-bit flip");
    }
    /* Forged unaligned traces_offset with recomputed header CRC */
    memcpy(corrupt, raw, raw_len);
    PlatoDbFileHeader fh;
    memcpy(&fh, corrupt, sizeof(fh));
    fh.traces_offset += 16u;
    fh.header_crc32c = plato_crc32c(&fh, offsetof(PlatoDbFileHeader, header_crc32c));
    memcpy(corrupt, &fh, sizeof(fh));
    CHECK(write_raw(p_bad, corrupt, raw_len) == 0 && plato_db_open_mmap(p_bad, &loaded, NULL) == -1,
          "reject forged unaligned traces_offset");
    free(corrupt);
    free(raw);
    printf("[PASS] 3. .platodb corruption/truncation/forgery rejection\n");

    /* 4. CRC32C WAL replay, torn-tail recovery, mid-stream corruption stop, and idempotency */
    float row_a[PLATO_DIM], row_b[PLATO_DIM], row_c[PLATO_DIM], row_u[PLATO_DIM], row_u2[PLATO_DIM];
    fill_trace(row_a, 200.0f);
    fill_trace(row_b, 201.0f);
    fill_trace(row_c, 202.0f);
    fill_trace(row_u, 999.0f);
    fill_trace(row_u2, 555.0f);

    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 1u, N, row_a) == 0, "wal append 1");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 2u, N + 1u, row_b) == 0, "wal append 2");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 3u, N + 2u, row_c) == 0, "wal append 3");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_UPDATE_TRACE, 4u, 5u, row_u) == 0, "wal update 4");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_UPDATE_TRACE, 5u, N + 1u, row_u2) == 0, "wal update 5");

    PlatoDbRecoveryStats rs;
    CHECK(plato_db_open_recover(p_db, &loaded, &rs) == 0, "recover clean WAL");
    CHECK(rs.wal_replayed == 5u && rs.wal_corrupt_detected == 0 && rs.checkpointed == 1 && rs.wal_seq == 5u,
          "clean WAL stats");
    CHECK(loaded.n_traces == N + 3u, "recovered trace count");
    CHECK(loaded.traces[5u * PLATO_DIM] == 999.0f, "recovered update on base row");
    CHECK(loaded.traces[(N + 1u) * PLATO_DIM] == 555.0f, "recovered update on appended row");
    CHECK(loaded.traces[(N + 2u) * PLATO_DIM] == 202.0f, "recovered append 3");
    struct stat wst;
    CHECK(stat(p_wal, &wst) == 0 && wst.st_size == 0, "WAL truncated after checkpoint");
    plato_db_free(&loaded);

    /* 4b. Valid prefix + torn partial tail (100 bytes) */
    float row_d[PLATO_DIM], row_e[PLATO_DIM];
    fill_trace(row_d, 300.0f);
    fill_trace(row_e, 301.0f);
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 6u, N + 3u, row_d) == 0, "wal append 6");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 7u, N + 4u, row_e) == 0, "wal append 7");
    int wfd = open(p_wal, O_WRONLY | O_APPEND);
    CHECK(wfd >= 0, "open wal for torn tail");
    uint8_t junk[100];
    memset(junk, 0x5Au, sizeof(junk));
    CHECK(plato_db_write_all(wfd, junk, sizeof(junk)) == 0 && close(wfd) == 0, "append torn tail");

    CHECK(plato_db_open_recover(p_db, &loaded, &rs) == 0, "recover torn-tail WAL");
    CHECK(rs.wal_replayed == 2u && rs.wal_corrupt_detected == 1 && rs.wal_skipped_bytes == 100u &&
          rs.wal_seq == 7u && rs.checkpointed == 1, "torn-tail stats");
    CHECK(loaded.n_traces == N + 5u && loaded.traces[(N + 4u) * PLATO_DIM] == 301.0f,
          "torn-tail recovered exact prefix");
    CHECK(stat(p_wal, &wst) == 0 && wst.st_size == 0, "torn WAL truncated");
    plato_db_free(&loaded);

    /* 4c. Valid prefix + 1-bit corrupt record + valid record AFTER corrupt record (must stop at corrupt) */
    float row_f[PLATO_DIM], row_bad[PLATO_DIM], row_after[PLATO_DIM];
    fill_trace(row_f, 400.0f);
    fill_trace(row_bad, 401.0f);
    fill_trace(row_after, 402.0f);
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 8u, N + 5u, row_f) == 0, "wal append 8");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 9u, N + 6u, row_bad) == 0, "wal append 9");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_APPEND_TRACE, 10u, N + 7u, row_after) == 0, "wal append 10");
    size_t wlen = 0u;
    uint8_t *wbuf = read_raw(p_wal, &wlen);
    const size_t frame_sz = sizeof(PlatoDbWalRecHdr) + PLATO_DIM * sizeof(float);
    CHECK(wbuf != NULL && wlen == 3u * frame_sz, "read wal 3 frames");
    wbuf[frame_sz + sizeof(PlatoDbWalRecHdr) + 4u] ^= 0x04u; /* flip 1 bit in record 9 payload */
    CHECK(write_raw(p_wal, wbuf, wlen) == 0, "write corrupted wal");
    free(wbuf);

    CHECK(plato_db_open_recover(p_db, &loaded, &rs) == 0, "recover mid-corrupt WAL");
    CHECK(rs.wal_replayed == 1u && rs.wal_corrupt_detected == 1 &&
          rs.wal_skipped_bytes == 2u * frame_sz && rs.wal_seq == 8u, "mid-corrupt stops cleanly");
    CHECK(loaded.n_traces == N + 6u && loaded.traces[(N + 5u) * PLATO_DIM] == 400.0f,
          "only pre-corrupt prefix applied");
    plato_db_free(&loaded);

    /* 4d. Idempotent crash-between-rename-and-WAL-truncate (skip seq <= header.wal_seq) */
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_UPDATE_TRACE, 7u, 0u, row_u) == 0, "stale wal 7");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_UPDATE_TRACE, 8u, 0u, row_u) == 0, "stale wal 8");
    CHECK(plato_db_wal_append(p_db, PLATO_WAL_OP_UPDATE_TRACE, 9u, 0u, row_u2) == 0, "fresh wal 9");
    CHECK(plato_db_open_recover(p_db, &loaded, &rs) == 0, "recover idempotent WAL");
    CHECK(rs.wal_skipped_committed == 2u && rs.wal_replayed == 1u && rs.wal_seq == 9u &&
          loaded.traces[0] == 555.0f, "skipped already-committed seqs");
    plato_db_free(&loaded);

    /* 4e. Torn-only WAL (17 bytes, 0 replayed) */
    CHECK(write_raw(p_wal, junk, 17u) == 0, "write torn-only wal");
    CHECK(plato_db_open_recover(p_db, &loaded, &rs) == 0, "recover torn-only wal");
    CHECK(rs.wal_replayed == 0u && rs.wal_corrupt_detected == 1 && rs.wal_skipped_bytes == 17u &&
          rs.checkpointed == 0, "torn-only stats");
    CHECK(stat(p_wal, &wst) == 0 && wst.st_size == 0, "torn-only WAL truncated");
    plato_db_free(&loaded);
    printf("[PASS] 4. CRC32C WAL replay, torn-tail, 1-bit corrupt stop & idempotent recovery\n");

    /* 5. Concurrent multi-thread mmap readers + atomic writer on .platodb (0 SIGBUS) */
    const size_t CN = 128u;
    float *buf_a = (float *)malloc(CN * PLATO_DIM * sizeof(float));
    float *buf_b = (float *)malloc(CN * PLATO_DIM * sizeof(float));
    CHECK(buf_a && buf_b, "malloc concurrent buffers");
    for (size_t i = 0u; i < CN; i++) {
        fill_trace(buf_a + i * PLATO_DIM, 1.0f);
        fill_trace(buf_b + i * PLATO_DIM, 7.0f);
    }
    PlatoDB dba, dbb;
    CHECK(plato_db_build(buf_a, CN, 0, &dba) == 0 && plato_db_build(buf_b, CN, 0, &dbb) == 0,
          "build concurrent dbs");
    CHECK(plato_db_save_atomic(&dba, p_db) == 0, "seed concurrent db");

    pthread_t rth[4];
    MmapReaderArgs rargs[4];
    for (int t = 0; t < 4; t++) {
        rargs[t].path = p_db;
        rargs[t].stop = 0;
        rargs[t].err = 0;
        rargs[t].reads = 0;
        CHECK(pthread_create(&rth[t], NULL, platodb_reader_thread, &rargs[t]) == 0, "spawn reader");
    }
    for (int it = 0; it < 40; it++) {
        CHECK(plato_db_save_atomic((it & 1) ? &dbb : &dba, p_db) == 0, "concurrent atomic save");
    }
    int total_reads = 0;
    for (int t = 0; t < 4; t++) {
        __atomic_store_n(&rargs[t].stop, 1, __ATOMIC_RELEASE);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(rth[t], NULL);
        CHECK(rargs[t].err == 0, "concurrent platodb mmap reader clean");
        total_reads += rargs[t].reads;
    }
    printf("[PASS] 5. Concurrent 4-thread .platodb mmap readers (%d reads) + 40 atomic writers: 0 SIGBUS\n",
           total_reads);

    /* 6. Cross-process fork() reader/writer isolation stress */
    pid_t child = fork();
    CHECK(child >= 0, "fork");
    if (child == 0) {
        int err = 0;
        for (int it = 0; it < 80; it++) {
            PlatoDB cdb;
            memset(&cdb, 0, sizeof(cdb));
            if (plato_db_open_mmap(p_db, &cdb, NULL) != 0) { err = 1; break; }
            float v0 = cdb.traces[0];
            if ((v0 != 1.0f && v0 != 7.0f) || plato_db_verify_crc(&cdb) != 0u) {
                plato_db_free(&cdb);
                err = 2;
                break;
            }
            plato_db_free(&cdb);
        }
        _exit(err);
    }
    for (int it = 0; it < 40; it++) {
        CHECK(plato_db_save_atomic((it & 1) ? &dba : &dbb, p_db) == 0, "parent fork atomic save");
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "forked mmap reader exited cleanly");
    plato_db_free(&dba);
    plato_db_free(&dbb);
    free(buf_a);
    free(buf_b);
    printf("[PASS] 6. Cross-process fork() .platodb mmap/writer isolation: 0 SIGBUS\n");

    /* 7. Concurrent xenodb_write_bf16 atomic writer + xenodb_query_ge mmap readers */
    const size_t XN = XDB_TILE_ROWS * 2u;
    uint16_t *xa = (uint16_t *)malloc(XN * sizeof(uint16_t));
    uint16_t *xb = (uint16_t *)malloc(XN * sizeof(uint16_t));
    CHECK(xa && xb, "malloc xenodb concurrent arrays");
    for (size_t i = 0u; i < XN; i++) {
        xa[i] = (uint16_t)(f2u_local((i < 123u) ? 100.0f : 1.0f) >> 16);
        xb[i] = (uint16_t)(f2u_local((i < 777u) ? 100.0f : 1.0f) >> 16);
    }
    CHECK(xenodb_write_bf16(p_xdb, xa, XN) == 0, "seed xenodb");
    pthread_t xth[4];
    XdbReaderArgs xargs[4];
    for (int t = 0; t < 4; t++) {
        xargs[t].path = p_xdb;
        xargs[t].exp_a = 123u;
        xargs[t].exp_b = 777u;
        xargs[t].stop = 0;
        xargs[t].err = 0;
        xargs[t].queries = 0;
        CHECK(pthread_create(&xth[t], NULL, xenodb_reader_thread, &xargs[t]) == 0, "spawn xdb reader");
    }
    for (int it = 0; it < 30; it++) {
        CHECK(xenodb_write_bf16(p_xdb, (it & 1) ? xb : xa, XN) == 0, "concurrent atomic xenodb write");
    }
    int total_q = 0;
    for (int t = 0; t < 4; t++) __atomic_store_n(&xargs[t].stop, 1, __ATOMIC_RELEASE);
    for (int t = 0; t < 4; t++) {
        pthread_join(xth[t], NULL);
        CHECK(xargs[t].err == 0, "concurrent xenodb reader clean");
        total_q += xargs[t].queries;
    }
    free(xa);
    free(xb);
    printf("[PASS] 7. Concurrent 4-thread .xenodb atomic write/mmap read (%d queries): 0 SIGBUS\n",
           total_q);

    plato_db_free(&db);
    free(traces);
    unlink(p_db);
    unlink(p_wal);
    unlink(p_lock);
    unlink(p_bad);
    unlink(p_xdb);
    printf("PLATO-DB PERSIST & ISOLATION: ALL CHECKS PASS\n");
    return 0;
}
