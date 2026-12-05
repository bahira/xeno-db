# XENO DB

A compressed columnar OLAP store: query the compressed data with min/max
pushdown instead of decompressing it.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Two implementations in the parent project

| Path | What | Portability |
|---|---|---|
| `suite/xenodb.c` + `test_db.c` | on-disk columnar store, per-tile min/max pushdown | POSIX `mmap`/`open` |
| `miracles/xenodb.c` + `xenodb_demo.py` | 12 GiB / 3.22B-row store queried from Python via ctypes | Linux build of the shared library |

## Measured

- Linux run: 12.00 GiB / 3.22B rows -> 860.73 MiB (7.00%); COUNT=3,221,225,472,
  151 hits, 211 anomalies, 50/50 round-trip; `WHERE val > 18.0` in 3.69 ms
  (99.9232% pruned).
- WSL Ubuntu 24.04 (this repo's audit): `test_db` 32 MiB -> 22.17 MiB (69.29%),
  roundtrip `memcmp == 0`, `WHERE x>=64.0` pruned 3891/4096 tiles, COUNT exact.

Honest note from the WSL run: the pushdown query was **0.12x** (slower) on a
2-core machine under WSL, despite pruning 95% of the tiles. The pushdown wins on
I/O-bound stores, not necessarily on a warm 32 MiB in page cache.

Re-run here (WSL, 2 cores, gcc 13.3): `32.0 MiB -> 22.17 MiB (69.29%)`,
`Roundtrip memcmp==0: EXACT`, `Pruned=3891/4096 tiles`, `COUNT=84115 (EXACT)` --
identical to the audit above. The pushdown speed is the only unstable column and
was **slower** in this session: over three runs `Raw 21-28 ms vs XenoDB
72-132 ms` (**0.21x-0.37x**). An earlier run reported 6.5x-8.3x and the audit
0.12x; they do not reproduce together, so treat the speedup as workload-, cache-
and core-dependent, not as a fixed win.

Profiled why (WSL, this machine): the cost is **not** the per-tile decode but the
`mmap` page faults. Touching every page of the 22 MiB store takes 250-390 ms
(~50 us per page under WSL), and `MAP_POPULATE` costs the same (225-287 ms), so no
mapping flag avoids it. The directory-only loop is 0.01 ms once pages are
resident. That is why a query that reads only 205 tiles still costs tens of ms,
and why it cannot beat scanning an array that is already in RAM (never mapped).

The fair baseline is decompress-everything-then-scan, now printed by `test_db`
(`read_all_bf16` + linear scan, COUNT checked `EXACT`): pushdown was
`0.81x-4.5x` that baseline over noisy runs, i.e. usually faster, but not
guaranteed on 2 loaded cores. Byte counts (ratio, COUNT, pruning) are stable;
times are not.

**Fixed:** `xenodb_query_ge` now reuses a persistent mapping (single-entry cache
keyed by path+inode+size+mtime, invalidated when the file changes) instead of
`mmap`+`munmap` on every call. `test_db` measures it: the cold first query still
pays the page faults (`268-556 ms`), but the next 50 average **11-14 ms/query**
(**21x-40x** faster, COUNT `EXACT`). The warm time is the real per-tile decode;
the mapping was the rest. This is the OLAP case (many queries on one store); a
single one-shot query still pays the first mapping. `pread` was measured too and
is not faster here (200 ms to copy 23 MiB on WSL). The cache is tested: `test_db`
rewrites the store with different data and asserts the next query returns the new
`COUNT` (`16777216`, `sum_err=0`) instead of the stale `84115`. Under
ASan+UBSan+LeakSanitizer the whole run exits 0 with **zero sanitizer reports**
(the retained fd/mapping is process-lifetime by design, not a tracked leak).

The `miracles/` store is not runnable here: it needs the Linux shared library
and the 12 GiB / 3.22B-row corpus.

Re-ran the `miracles/` demo here (Windows, MinGW gcc 15.2, ctypes, 16 GB RAM),
after building `xenodb.dll` with the command in `xenodb_demo.py`:

```
Ingest & Compress 12.00 GiB -> 860.73 MiB (7.00% | x14.3) in 42.27s
[SQL 1] COUNT=3,221,225,472 | AVG=-0.000015 | MIN=-1.000 | MAX=85.00   (0.58 ms)
[SQL 2] WHERE val>18.0: 32.56 ms | Pruned=99.9232% | Hits=151 | MAX=85.00
[SQL 3] Anomalies=211
[AUDIT] 50/50 tiles memcmp==0 | VmHWM: 927656 kB
```

The compression ratio, COUNT, 151 hits, 211 anomalies, 99.9232% pruning and
50/50 round-trip match the README exactly. The `WHERE` query took 32.56 ms here
against 3.69 ms in the 8-core Linux run; that column is core-count dependent.

`suite/run_real_corpus.py` was run here for **part 1 only** (after
`apt install python3-numpy python3-pandas python3-sklearn` and building
`libxenodb.so` from `suite/xenodb.c`): the real sklearn BreastCancer 4M-row
column compresses to `69.29%`, and `WHERE mean_area >= 1500` gives
`COUNT=98418` exactly matching Pandas with `sum_err=0` (one run: XenoDB
10.57 ms vs Pandas 13.34 ms). Parts 2-3 cannot run here: they call
`xenofs_pack_unified4k_bf16` (not exported by any library in this workspace)
and load `libpython3.11.so` (absent). The script is kept as pasted for the
Linux setup it was written for.

## Build and run

```bash
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -I. test_db.c xenodb.c -lm -o test_db
./test_db
```

## Honest limits

- Linux/POSIX only (`mmap`, `open`).
- The Python demo needs the shared library built on Linux.
- Pushdown speed depends on the storage being I/O-bound; see the WSL note.

## License

MIT.
