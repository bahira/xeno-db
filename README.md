<div align="center">

# `xeno-db`

**Compressed Columnar OLAP Store with Min/Max Pushdown, Certified Exact `TOP-K` (`S7`) & Cross-Model `PLATO-DB` (`S8`)**

[![CI](https://github.com/bahira/xeno-db/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-db/actions/workflows/ci.yml)
[![CUDA Compile](https://github.com/bahira/xeno-db/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/xeno-db/actions/workflows/cuda-compile.yml)
[![Shift-Left](https://github.com/bahira/xeno-db/actions/workflows/shift-left.yml/badge.svg)](https://github.com/bahira/xeno-db/actions/workflows/shift-left.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Observatory-22c55e?logo=github)](https://bahira.github.io/xeno-db/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Live Observatory (`bahira.github.io/xeno-db`)](https://bahira.github.io/xeno-db/)** · **[Architecture](#architecture)** · **[Measured Benchmarks](#measured-benchmarks)** · **[S7 & S8 `PLATO-DB`](#s7-xeno-db-omega-olap-2026-12-21--s8-plato-db-2026-12-24)** · **[Build & Run](#build-and-run)** · **[Honest Limits](#honest-limits)**

</div>

---

A compressed columnar OLAP store: query compressed tiles directly with min/max pushdown, certified branch-and-bound exact `TOP-K`, and `CRC32C` integrity instead of decompressing the entire dataset.

## Architecture

```mermaid
flowchart LR
    Q["SQL / Vector Query<br/>WHERE x >= T · TOP-K · P8 Adjoint"] --> DIR["Tile Directory<br/>min/max · AABB∩Ball · CRC32C"]
    DIR -->|"Prune 96.9%–99.92%"| SKIP["Skipped Tiles<br/>(0 bytes decoded)"]
    DIR -->|"Surviving Tiles"| DEC["Persistent mmap + Decode<br/>xenodb.c · xenodb_omega.h · plato_db.h"]
    DEC --> RES["Exact Result (memcmp == 0)<br/>COUNT / TOP-K / Dinkelbach / J-56"]
```

## Two Implementations

| Path | Role | Portability |
| :--- | :--- | :--- |
| `suite/xenodb.c` + `test_db.c` | On-disk columnar store, per-tile min/max pushdown, persistent mapping cache | POSIX `mmap`/`open` |
| `miracles/xenodb.c` + `xenodb_demo.py` | `12 GiB` / `3.22B`-row store queried from Python via `ctypes` | Linux shared library / Windows DLL |

## Measured Benchmarks

### 1. Core Columnar Store (`test_db` & `miracles/`)

| Environment / Run | Storage Ratio | Pruning & Correctness | Timing & Notes |
| :--- | :--- | :--- | :--- |
| **Linux 8c (`miracles/`)** | `12.00 GiB` / `3.22B` rows → **`860.73 MiB` (`7.00%`)** | `COUNT=3,221,225,472`, `151` hits, `211` anomalies, `50/50` round-trip, **`99.9232%`** pruned | `WHERE val > 18.0` in **`3.69 ms`** |
| **Windows MinGW gcc 15.2 (`miracles/`)** | `12.00 GiB` → **`860.73 MiB` (`7.00%`, `14.3×`)** in `42.27s` | `COUNT=3,221,225,472`, `151` hits, `211` anomalies, `99.9232%` pruned, `50/50` `memcmp==0` | `SQL 1` `0.58 ms`, `WHERE val>18.0` `32.56 ms`, `VmHWM: 927656 kB` (core-count dependent) |
| **DGX Spark (`GB10`, aarch64, warm cache)** | `32.0 MiB` → **`22.17 MiB` (`69.29%`)** | `3891/4096` tiles pruned, `COUNT=84115 (EXACT)`, `memcmp==0`, invalidation `16777216 == 16777216` (`sum_err=0.00e+00`) | Raw `5.70 ms` vs XenoDB **`1.56 ms` (`3.65×`)**; decompress+scan `25.27 ms` (**`16.20×`**); warm avg **`0.95 ms/query`** |
| **4-vCPU Xeon (`suite/test_db.c`)** | `32 MiB` → **`22.17 MiB` (`69.29%`)** | `EXACT` | Pushdown **`1.52 ms`** vs raw `27.19 ms` (`17.83×`) / decompress+scan `59.78 ms` (`39.20×`), warm avg `0.88 ms/query` |
| **WSL 2-core (gcc 13.3, `test_db`)** | `32.0 MiB` → **`22.17 MiB` (`69.29%`)** | `3891/4096` tiles pruned, `COUNT=84115 (EXACT)`, `ASan/UBSan/LSan` exit `0` | **Negative/cache-bound note**: cold `mmap` page faults `250–390 ms` (`MAP_POPULATE` `225–287 ms`; `pread` `200 ms`) gave `0.12×`–`0.37×` vs warm RAM array (`Raw 21–28 ms vs XenoDB 72–132 ms`) and `0.81×–4.5×` vs decompress+scan. Persistent mapping cache cut repeat queries from `268–556 ms` cold to **`11–14 ms/query` (`21×–40×`)**. |
| **Real `sklearn` BreastCancer 4M rows (`run_real_corpus.py` part 1)** | **`69.29%`** | `WHERE mean_area >= 1500`: `COUNT=98418`, `sum_err=0` vs Pandas | XenoDB `10.57 ms` vs Pandas `13.34 ms` (single run; parts 2–3 now use `libxenodb.so` `XDB2` + portable `sysconfig`/`sys.executable` lookup) |

## S7 `XENO-DB-OMEGA-OLAP` (`2026-12-21`) & S8 `PLATO-DB` (`2026-12-24`)

### S7: Certified Exact `TOP-K` (`suite/xenodb_omega.h`)

CI-tested with GCC `-O3 -Werror` + ASan/UBSan:

- **`skewed-hot-2` (`1M` FP32 rows, `k=8`):** **`254/256` tiles pruned (`99.2%`)**, `8 192` rows scanned, **`0.464 ms` vs `2.461 ms` brute (`5.3×`)**, `0` drift, tampered CRC rejected (`rc = -2`).
- **`uniform-dense` (`1M` FP32 rows, `k=8`):** **`248/256` tiles pruned (`96.9%`)**, `32 768` rows scanned, **`1.837 ms` vs `2.462 ms` brute (`1.34×`)**, `0` drift.

### S8: `PLATO-DB` (`suite/plato_db.h`)

Header-only C99 cross-model 256-byte trace store tested in `suite/test_plato_db.c` with GCC `-std=c99 -O3 -Wall -Wextra -Werror` and ASan/UBSan on `x86_64` and `ubuntu-24.04-arm` (CI run [`51487449716`](https://github.com/bahira/xeno-db/actions/runs/51487449716) `success`, Pages deploy `51487447039` `success`):

- **CRC32C tile integrity:** `0` errors clean, exact `1` error on 1-bit flip tamper rejection.
- **Plato P8 Adjoint query (`s * Q * R^T`, full-rank `O(64)` rotation, `0` index rebuilds):** **`16/16` exact MIP & cluster** (unaligned control: `0/16`), **`99.61%` tiles pruned**.
- **J-55 Certified Pruned Dinkelbach ratio Top-1:** `lam=1.884922732` (**`diff=0.00e+00`** vs brute), `idx=2365 (== 2365)`, **`iters=2`**, **`88.28%` pruned**, negative denominator rejected (`rc = -2`).
- **J-56 Dream-Logic rank-1 query exclusion:** **`trapped=8/8 -> recovered=8/8`**, `min |u_hat.u|=0.999687` (`0` key rebuilds).
- **P8 Higham polar Procrustes fit (`plato_procrustes_fit`):** reentrant FP64 scaled polar iteration recovering `(R, s)` (`s = trace(R^T M) / ||A||_F^2`, `orth_err < 1e-11`) directly matching `plato_db_query_adjoint`.
- **P8 boilerplate-dilution guard (`plato_strip_boilerplate_mean_pool`):** excludes fixed trailing template tokens before mean-pooling, preventing the measured `tail_k=4` OOD collapse (`66.7% → 16.7%` Top-1).

### DGX Spark CUDA (`S8-GPU PLATO-DB`, `suite/plato_db_cuda.cu`)

Zero-dependency CUDA C++17 trace store on `cudaMallocManaged` coherent unified memory (`1` warp/tile AABB∩Ball pruning, `P8` Adjoint, `J-55` Dinkelbach, `J-56` Dream-Logic, scales `16k` parity → `262k`/`1M` traces). CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

```bash
git pull && bash suite/dgx_spark_bench.sh
```

## Build and Run

```bash
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -I. test_db.c xenodb.c -lm -o test_db
./test_db
```

## Honest Limits

- Linux/POSIX only (`mmap`, `open`) for `suite/xenodb.c`; the Python demo needs the built shared library (`libxenodb.so` / `xenodb.dll`).
- Pushdown speed is workload-, cache-, and core-count dependent: on 2-core WSL cold `mmap`, page faults (`~50 µs/page`) dominate and can make one-shot queries slower than scanning a RAM-resident array (`0.12×–0.37×`). Byte counts (ratio, `COUNT`, pruning) are stable; timings are not.
- `run_real_corpus.py` auto-builds `libxenodb.so` (`XDB2`) in a temporary directory using `gcc` and requires `numpy` (plus `pandas`/`scikit-learn` for part 1); part 3 uses `sysconfig`/`sys.executable` instead of a hardcoded `libpython3.11.so`.
- Earlier conflicting WSL `6.5×–8.3×` vs `0.12×` timings did not reproduce together and are kept flagged as unstable.

## XENO 20-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v2.6.1` (`C99 / AVX-512 VNNI / 0-import WASM32 SIMD128 / CUDA / WGSL, 11-tool MCP + SE(3) WASM + Lean 4 proofs`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`MIT`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`MIT`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`MIT`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
