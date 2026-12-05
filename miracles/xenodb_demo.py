#!/usr/bin/env python3
# xenodb_demo.py - drive the XenoDB shared library through ctypes.
#
#   Linux:   gcc -shared -fPIC -O3 -mavx2 -mfma -ffp-contract=off -fopenmp xenodb.c -lm -o libxenodb.so
#            python3 xenodb_demo.py
#   Windows: gcc -shared -O3 -mavx2 -mfma -ffp-contract=off -fopenmp xenodb.c -lm -o xenodb.dll -Wl,--export-all-symbols
#            python xenodb_demo.py
import ctypes
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.platform == "win32":
    # Python 3.8+ no longer resolves DLL dependencies through PATH; the MinGW
    # OpenMP runtime lives next to gcc, so register that directory explicitly.
    gcc = shutil.which("gcc")
    if gcc:
        os.add_dll_directory(os.path.dirname(gcc))
LIBNAME = "xenodb.dll" if sys.platform == "win32" else "libxenodb.so"
lib = ctypes.CDLL(os.path.join(HERE, LIBNAME))

lib.xenodb_create.argtypes = [ctypes.c_uint64]
lib.xenodb_create.restype = ctypes.c_void_p
lib.xenodb_used_bytes.argtypes = [ctypes.c_void_p]
lib.xenodb_used_bytes.restype = ctypes.c_uint64
lib.xenodb_agg_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
lib.xenodb_query_gt.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64)]
lib.xenodb_anomaly_mri.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
lib.xenodb_anomaly_mri.restype = ctypes.c_uint64
lib.xenodb_verify_tile.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
lib.xenodb_verify_tile.restype = ctypes.c_int
lib.xenodb_peak_rss_kb.argtypes = []
lib.xenodb_peak_rss_kb.restype = ctypes.c_uint64
lib.xenodb_free.argtypes = [ctypes.c_void_p]

NTILES = 196608  # 3,221,225,472 FP32 rows = 12.00 GiB logical
t0 = time.perf_counter()
db = lib.xenodb_create(NTILES)
t1 = time.perf_counter()
used = lib.xenodb_used_bytes(db)
logical = NTILES * 16384 * 4

cnt, s, mn, mx = ctypes.c_uint64(), ctypes.c_double(), ctypes.c_float(), ctypes.c_float()
tq0 = time.perf_counter()
lib.xenodb_agg_all(db, ctypes.byref(cnt), ctypes.byref(s), ctypes.byref(mn), ctypes.byref(mx))
tq1 = time.perf_counter()

f_cnt, f_mx, f_pruned = ctypes.c_uint64(), ctypes.c_float(), ctypes.c_uint64()
tf0 = time.perf_counter()
lib.xenodb_query_gt(db, 18.0, ctypes.byref(f_cnt), ctypes.byref(f_mx), ctypes.byref(f_pruned))
tf1 = time.perf_counter()

tm0 = time.perf_counter()
n_anom = lib.xenodb_anomaly_mri(db, 1000000)
tm1 = time.perf_counter()

buf = np.empty(16384, dtype=np.float32)
ok = sum(lib.xenodb_verify_tile(db, int((i * 7919) % NTILES), buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) for i in range(50))

hwm_kb = lib.xenodb_peak_rss_kb()

print("=== XENODB + PYTHON CTYPES (3.22 BILLION ROWS = 12.00 GiB IN-RAM) ===")
print(f"Ingest & Compress 12.00 GiB -> {used/1048576:.2f} MiB ({100*used/logical:.2f}% | x{logical/used:.1f}) in {t1-t0:.2f}s")
print(f"[SQL 1] SELECT COUNT(*),SUM,AVG,MIN,MAX (3.22B rows, 0 decomp): {(tq1-tq0)*1e3:.2f} ms ({logical/1e9/(tq1-tq0):.1f} GB/s!)")
print(f"        COUNT={cnt.value:,} | AVG={s.value/cnt.value:.6f} | MIN={mn.value:.3f} | MAX={mx.value:.2f}")
print(f"[SQL 2] SELECT COUNT(*),MAX WHERE val>18.0: {(tf1-tf0)*1e3:.2f} ms ({logical/1e9/(tf1-tf0):.1f} GB/s!) | Pruned={100*f_pruned.value/NTILES:.4f}% | Hits={f_cnt.value} | MAX={f_mx.value:.2f}")
print(f"[SQL 3] SPECTRAL-MRI ANOMALY RADAR (3.22B rows): {(tm1-tm0)*1e3:.2f} ms ({logical/1e9/(tm1-tm0):.1f} GB/s!) | Anomalies={n_anom}")
print(f"[AUDIT] NumPy ctypes memcmp==0 (50 random tiles): {ok}/50 | VmHWM: {hwm_kb} kB")
lib.xenodb_free(db)
