#!/usr/bin/env python3
"""Real-corpus pass for XenoDB XDB2 (libxenodb.so).

Uses only supported libxenodb.so exports:
  - xenodb_write_bf16
  - xenodb_read_all_bf16
  - xenodb_query_ge

Builds libxenodb.so automatically into a temporary directory under /tmp if
--lib is omitted. Part 1 (sklearn BreastCancer + Pandas comparison) requires
numpy, pandas, and scikit-learn; Parts 2-3 require numpy.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Optional


class XenoDbStats(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint64),
        ("sum", ctypes.c_double),
        ("tiles_total", ctypes.c_uint64),
        ("tiles_pruned_max", ctypes.c_uint64),
        ("tiles_fast_min", ctypes.c_uint64),
        ("tiles_mantissa_skipped", ctypes.c_uint64),
    ]


def build_libxenodb(out_dir: Path) -> Path:
    suite_dir = Path(__file__).resolve().parent
    src = suite_dir / "xenodb.c"
    if not src.is_file():
        raise FileNotFoundError(f"missing C source: {src}")
    compiler = shutil.which("gcc") or shutil.which("cc")
    if not compiler:
        raise RuntimeError("no C compiler (gcc/cc) found in PATH; pass --lib explicitly")
    so_path = out_dir / "libxenodb.so"
    cmd = [
        compiler,
        "-shared",
        "-fPIC",
        "-O2",
        "-std=gnu99",
        "-fopenmp",
        f"-I{suite_dir}",
        str(src),
        "-lm",
        "-pthread",
        "-o",
        str(so_path),
    ]
    subprocess.check_call(cmd)
    return so_path


def load_libxenodb(lib_path: Path) -> ctypes.CDLL:
    db = ctypes.CDLL(str(lib_path))
    db.xenodb_write_bf16.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t]
    db.xenodb_write_bf16.restype = ctypes.c_int
    db.xenodb_read_all_bf16.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    db.xenodb_read_all_bf16.restype = ctypes.c_int
    db.xenodb_query_ge.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.POINTER(XenoDbStats)]
    db.xenodb_query_ge.restype = ctypes.c_int
    return db


def find_sample_binary() -> Optional[Path]:
    """Portable replacement for hardcoded libpython3.11.so path."""
    candidates: list[Path] = []
    libdir = sysconfig.get_config_var("LIBDIR")
    for key in ("INSTSONAME", "LDLIBRARY"):
        name = sysconfig.get_config_var(key)
        if libdir and name:
            candidates.append(Path(libdir) / name)
    if sys.executable:
        candidates.append(Path(sys.executable))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _pack_verify_query(db: ctypes.CDLL, path: Path, col_u16, threshold: float = 1.0):
    import numpy as np

    p_bytes = os.fsencode(path)
    ptr = col_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    rc = db.xenodb_write_bf16(p_bytes, ptr, len(col_u16))
    if rc != 0:
        raise RuntimeError(f"xenodb_write_bf16 failed (rc={rc}) for {path}")

    out_u16 = np.empty_like(col_u16)
    out_rows = ctypes.c_size_t(0)
    rc = db.xenodb_read_all_bf16(
        p_bytes,
        out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        len(out_u16),
        ctypes.byref(out_rows),
    )
    if rc != 0 or out_rows.value != len(col_u16) or not np.array_equal(col_u16, out_u16):
        raise RuntimeError(f"xenodb_read_all_bf16 round-trip failed (rc={rc}) for {path}")

    st = XenoDbStats()
    rc = db.xenodb_query_ge(p_bytes, ctypes.c_float(threshold), ctypes.byref(st))
    if rc != 0:
        raise RuntimeError(f"xenodb_query_ge failed (rc={rc}) for {path}")
    return path.stat().st_size, st


def run_corpus(db: ctypes.CDLL, work_dir: Path, skip_sklearn: bool = False) -> int:
    import numpy as np

    def f32_to_bf16(arr):
        u = arr.astype(np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

    def bf16_to_f32(u16):
        return (u16.astype(np.uint32) << 16).view(np.float32)

    # 1. Real sklearn Breast Cancer column in XenoDB vs Pandas
    if not skip_sklearn:
        try:
            import pandas as pd
            from sklearn.datasets import load_breast_cancer
        except ImportError as exc:
            print(f"[SKIP] Part 1 (sklearn/pandas unavailable: {exc})")
        else:
            bc = load_breast_cancer()
            col_raw = np.tile(bc.data[:, 3], 7030)[:4_000_000].astype(np.float32)
            col_bf16 = np.ascontiguousarray(f32_to_bf16(col_raw))
            col_f32_exact = bf16_to_f32(col_bf16)

            xdb_path = work_dir / "cancer_area_4m.xenodb"
            p_bytes = os.fsencode(xdb_path)
            rc = db.xenodb_write_bf16(
                p_bytes, col_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(col_bf16)
            )
            if rc != 0:
                raise RuntimeError(f"xenodb_write_bf16 failed (rc={rc})")

            df = pd.DataFrame({"mean_area": col_f32_exact})
            t0 = time.perf_counter()
            pd_sub = df[df["mean_area"] >= 1500.0]["mean_area"]
            pd_cnt, pd_sum = len(pd_sub), float(pd_sub.astype(np.float64).sum())
            dt_pd = (time.perf_counter() - t0) * 1e3

            st = XenoDbStats()
            t1 = time.perf_counter()
            rc = db.xenodb_query_ge(p_bytes, ctypes.c_float(1500.0), ctypes.byref(st))
            dt_xdb = (time.perf_counter() - t1) * 1e3
            if rc != 0:
                raise RuntimeError(f"xenodb_query_ge failed (rc={rc})")
            fsize = xdb_path.stat().st_size

            print(
                f"[Real sklearn BreastCancer 4M Rows -> .xenodb XDB2] "
                f"{len(col_bf16) * 2 / 1e6:.2f} MB -> {fsize / 1e6:.2f} MB "
                f"({100 * fsize / (len(col_bf16) * 2):.2f}%)"
            )
            speedup = dt_pd / dt_xdb if dt_xdb > 0 else float("inf")
            print(
                f"  Pandas WHERE>=1500: {dt_pd:.2f} ms vs XenoDB: {dt_xdb:.2f} ms "
                f"(x{speedup:.2f}) | COUNT={st.count}=={pd_cnt} | sum_err={abs(st.sum - pd_sum):.2e}"
            )
            if st.count != pd_cnt or abs(st.sum - pd_sum) >= 1e-2:
                raise AssertionError(
                    f"query mismatch: count {st.count} vs {pd_cnt}, sum {st.sum} vs {pd_sum}"
                )

    # 2. Per-layer pathology breakdown of XDB2 (Top7-3Bit, 4 MiB BF16 per layer)
    rng = np.random.default_rng(2026)
    layers = {
        "RMSNorm (1.0 + 1% outliers>12)": np.where(
            rng.random(2_097_152) < 0.01,
            14.0 + rng.normal(0, 2, 2_097_152),
            1.0 + rng.normal(0, 0.002, 2_097_152),
        ),
        "QKV_Proj N(0, 0.02)": rng.normal(0.0, 0.02, 2_097_152),
        "Down_Proj (Student-t df=2.5)": rng.standard_t(2.5, 2_097_152) * 0.015,
        "ReLU_Sparse (55% zeros)": np.where(
            rng.random(2_097_152) < 0.55,
            0.0,
            np.abs(rng.normal(0, 0.05, 2_097_152)),
        ),
        "AdamW_v (wide positive exp)": np.exp(rng.uniform(-16, -2, 2_097_152)),
    }

    print("\n[XDB2 Top7-3Bit Per-Layer Pathology Breakdown (4.00 MiB BF16 each)]")
    for idx, (name, arr) in enumerate(layers.items()):
        bf = np.ascontiguousarray(f32_to_bf16(arr))
        xdb_path = work_dir / f"layer_{idx}.xenodb"
        fsize, st = _pack_verify_query(db, xdb_path, bf, threshold=1.0)
        raw_bytes = bf.size * 2
        pct = 100.0 * fsize / raw_bytes
        print(
            f"  {name:32s} -> {pct:6.2f}% | tiles={st.tiles_total:3d} "
            f"pruned_max={st.tiles_pruned_max:3d} fast_min={st.tiles_fast_min:3d} "
            f"mant_skip={st.tiles_mantissa_skipped:3d}"
        )

    # 3. Real Python runtime binary viewed as uint16 -> XDB2 lossless round-trip
    sample_bin = find_sample_binary()
    if sample_bin is None:
        print("\n[SKIP] Part 3 (no libpython or sys.executable binary found)")
    else:
        raw_bytes = sample_bin.read_bytes()
        n_u16 = len(raw_bytes) // 2
        u16_arr = np.frombuffer(raw_bytes[: n_u16 * 2], dtype=np.uint16).copy()
        xdb_path = work_dir / "python_runtime_raw.xenodb"
        fsize, st = _pack_verify_query(db, xdb_path, u16_arr, threshold=1.0)
        print(
            f"\n[Real Disk Binary {sample_bin.name} ({len(raw_bytes) / (1024 * 1024):.2f} MiB) "
            f"-> XDB2] {100.0 * fsize / (n_u16 * 2):.2f}% | tiles={st.tiles_total} lossless=OK"
        )

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run real-corpus XenoDB XDB2 suite.")
    ap.add_argument("--lib", type=Path, default=None, help="Path to prebuilt libxenodb.so")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional working directory (default: temporary dir under /tmp, removed on exit)",
    )
    ap.add_argument(
        "--skip-sklearn",
        action="store_true",
        help="Skip Part 1 (sklearn BreastCancer vs Pandas comparison)",
    )
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="xeno_db_corpus_") as td:
        tmp_dir = Path(td)
        work_dir = args.out_dir if args.out_dir is not None else tmp_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        lib_path = args.lib if args.lib is not None else build_libxenodb(tmp_dir)
        db = load_libxenodb(lib_path)
        return run_corpus(db, work_dir, skip_sklearn=args.skip_sklearn)


if __name__ == "__main__":
    raise SystemExit(main())
