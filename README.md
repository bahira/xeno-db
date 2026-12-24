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

## S7 `XENO-DB-OMEGA-OLAP` (`2026-12-21`)

Clean-room certified exact `TOP-K` branch-and-bound + CRC32C tile integrity (`suite/xenodb_omega.h`, CI-tested with GCC `-O3 -Werror` + ASan/UBSan):
- **`skewed-hot-2` (`1M` FP32 rows, `k=8`):** **`254/256` tiles pruned (`99.2%`)**, `8 192` rows scanned, **`0.464 ms` vs `2.461 ms` brute (`5.3×`)**, `0` drift, tampered CRC rejected (`rc = -2`).
- **`uniform-dense` (`1M` FP32 rows, `k=8`):** **`248/256` tiles pruned (`96.9%`)**, `32 768` rows scanned, **`1.837 ms` vs `2.462 ms` brute (`1.34×`)**, `0` drift.
- Original `suite/test_db.c` (`32 MiB → 22.17 MiB`, 4-vCPU Xeon): **`1.52 ms` pushdown vs `27.19 ms` raw (`17.83×`) / `59.78 ms` decompress+scan (`39.20×`)**, warm avg `0.88 ms/query`.
- Interactive Observatory page: **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)**.

## S8 `PLATO-DB` (`2026-12-24`)

Header-only C99 cross-model 256-byte trace store (`suite/plato_db.h`, tested in `suite/test_plato_db.c` with GCC `-std=c99 -O3 -Wall -Wextra -Werror` and ASan/UBSan on `x86_64` and `ubuntu-24.04-arm` — CI run [`51487449716`](https://github.com/bahira/xeno-db/actions/runs/51487449716) `success`, Pages deploy `51487447039` `success`):
- **CRC32C tile integrity:** `0` errors clean, exact `1` error on 1-bit flip tamper rejection.
- **Plato P8 Adjoint query (`s * Q * R^T`, full-rank `O(64)` rotation, `0` index rebuilds):** **`16/16` exact MIP & cluster** (unaligned control: `0/16`), **`99.61%` tiles pruned**.
- **J-55 Certified Pruned Dinkelbach ratio Top-1:** `lam=1.884922732` (**`diff=0.00e+00`** vs brute), `idx=2365 (== 2365)`, **`iters=2`**, **`88.28%` pruned**, negative denominator rejected (`rc = -2`).
- **J-56 Dream-Logic rank-1 query exclusion:** **`trapped=8/8 -> recovered=8/8`**, `min |u_hat.u|=0.999687` (`0` key rebuilds).

### DGX Spark CUDA (`S8-GPU PLATO-DB`, `suite/plato_db_cuda.cu`)

Zero-dependency CUDA C++17 trace store on `cudaMallocManaged` coherent unified memory (`1` warp/tile AABB∩Ball pruning, `P8` Adjoint, `J-55` Dinkelbach, `J-56` Dream-Logic, scales `16k` parity → `262k`/`1M` traces):

```bash
git pull && bash suite/dgx_spark_bench.sh
```

CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

## XENO 13-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Hub (`M1`–`M10` & `S1`–`S10` + Fanfare) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `XENO-PTE`, `XENO-LAZARUS`, `XPv4-ADAPTIVE`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v1.6.0 compiler (C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT) & `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT (`299.38 GG/s`), `SPUR-KAN` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1 VAEKTOR-CERTIFIED` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF CI boot) + `XENO-BARE-BRAIN` (`B11`+`B12`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (JS/C99/WASM) + `S2` branch-and-bound | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certificates + `S3` super-page router | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) Lie transport + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | Lossless screen-capture codec + `S6` CRC32C GF(2) tile self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Compressed columnar OLAP + `S7` certified exact `TOP-K` + `S8 PLATO-DB` + CRC32C | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |

## Repeated on DGX Spark (GB10, aarch64, warm page cache)

```
[libxenodb.so Disk OLAP] 32.0 MiB -> 22.17 MiB (69.29%) | Roundtrip memcmp==0: EXACT
  Query WHERE x>=64.0: Raw=5.70 ms vs XenoDB=1.56 ms (x3.65!) | Pruned=3891/4096 tiles | COUNT=84115 (EXACT)
  Fair baseline: full decompress+scan=25.27 ms vs XenoDB=1.56 ms (x16.20) | COUNT=84115 (EXACT)
  Repeat (persistent map): cold first=1.56 ms, warm avg=0.95 ms/query (x1.6) | COUNT=84115 (EXACT)
  Cache invalidation (rewrite): COUNT=16777216 == 16777216, sum_err=0.00e+00 (OK)
```

With pages resident, the mmap page-fault penalty that made the 2-core WSL audit slow
disappears: pushdown is 3.65x faster than raw scanning and 16.2x faster than full
decompress+scan (warm persistent-map 0.95 ms/query).
