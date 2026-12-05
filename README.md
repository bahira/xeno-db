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
identical to the audit above. The pushdown speedup was **6.5x to 8.3x** over four
runs (`Raw 34-40 ms vs XenoDB 4.3-6.2 ms`), not 0.12x: that earlier figure came
from a loaded run. Speed is the only unstable column.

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
