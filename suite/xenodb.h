#ifndef XENO_DB_H
#define XENO_DB_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XDB_TILE_ROWS 4096

typedef struct {
    uint64_t count;
    double   sum;
    uint64_t tiles_total;
    uint64_t tiles_pruned_max;
    uint64_t tiles_fast_min;
    uint64_t tiles_mantissa_skipped;
} XenoDbStats;

// Write a BF16 column (uint16_t array) to disk in .xenodb format (Top7-3Bit + tile stats)
int xenodb_write_bf16(const char* path, const uint16_t* col, size_t n_rows);

// Read & fully decompress .xenodb column back to uint16_t (lossless memcmp==0 check)
int xenodb_read_all_bf16(const char* path, uint16_t* out_col, size_t max_rows, size_t* out_rows);

// Zero-Decompression SQL Pushdown: SELECT COUNT(*), SUM(val) WHERE val >= threshold
int xenodb_query_ge(const char* path, float threshold, XenoDbStats* stats);

#ifdef __cplusplus
}
#endif
#endif
