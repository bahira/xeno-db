# run_real_corpus.py - real-corpus pass of the XENO suite (Linux run).
# Kept as pasted: it loads the .so libraries from /tmp/xeno_suite and the real
# ELF libpython3.11.so from /usr/lib, so it only runs on that Linux setup.
import ctypes, time, os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits

db = ctypes.CDLL("/tmp/xeno_suite/libxenodb.so")
fs = ctypes.CDLL("/tmp/xeno_suite/libxenofs.so")

class XenoDbStats(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint64),
        ("sum", ctypes.c_double),
        ("tiles_total", ctypes.c_uint64),
        ("tiles_pruned_max", ctypes.c_uint64),
        ("tiles_fast_min", ctypes.c_uint64),
        ("tiles_mantissa_skipped", ctypes.c_uint64),
    ]

class XenoUnifiedStats(ctypes.Structure):
    _fields_ = [
        ("n_tiles", ctypes.c_uint64),
        ("total_raw_bytes", ctypes.c_uint64),
        ("total_cmp_bytes", ctypes.c_uint64),
        ("counts_by_mode", ctypes.c_uint64 * 3),
        ("bytes_by_mode", ctypes.c_uint64 * 3),
    ]

db.xenodb_write_bf16.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t]
db.xenodb_read_all_bf16.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
db.xenodb_query_ge.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.POINTER(XenoDbStats)]
fs.xenofs_pack_unified4k_bf16.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t, ctypes.POINTER(XenoUnifiedStats)]

def f32_to_bf16(arr):
    u = arr.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

# 1. Real sklearn Breast Cancer column in XenoDB vs Pandas
bc = load_breast_cancer()
col_raw = np.tile(bc.data[:, 3], 7030)[:4_000_000].astype(np.float32)
col_bf16 = np.ascontiguousarray(f32_to_bf16(col_raw))
col_f32_exact = bf16_to_f32(col_bf16)

xdb_path = b"/tmp/xeno_suite/cancer_area_4m.xenodb"
db.xenodb_write_bf16(xdb_path, col_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(col_bf16))

df = pd.DataFrame({"mean_area": col_f32_exact})
t0 = time.perf_counter()
pd_sub = df[df["mean_area"] >= 1500.0]["mean_area"]
pd_cnt, pd_sum = len(pd_sub), float(pd_sub.astype(np.float64).sum())
dt_pd = (time.perf_counter() - t0) * 1e3

st = XenoDbStats()
t1 = time.perf_counter()
db.xenodb_query_ge(xdb_path, ctypes.c_float(1500.0), ctypes.byref(st))
dt_xdb = (time.perf_counter() - t1) * 1e3
fsize = os.path.getsize(xdb_path)

print(f"[Real sklearn BreastCancer 4M Rows -> .xenodb] {len(col_bf16)*2/1e6:.2f} MB -> {fsize/1e6:.2f} MB ({100*fsize/(len(col_bf16)*2):.2f}%)")
print(f"  Pandas WHERE>=1500: {dt_pd:.2f} ms vs XenoDB: {dt_xdb:.2f} ms (x{dt_pd/dt_xdb:.2f}!) | COUNT={st.count}=={pd_cnt} | sum_err={abs(st.sum-pd_sum):.2e}")
assert st.count == pd_cnt and abs(st.sum - pd_sum) < 1e-2

# 2. Per-layer pathology breakdown of Unified-4K (4 MiB per layer)
rng = np.random.default_rng(2026)
layers = {
    "RMSNorm (1.0 + 1% outliers>12)": np.where(rng.random(2_097_152) < 0.01, 14.0 + rng.normal(0, 2, 2_097_152), 1.0 + rng.normal(0, 0.002, 2_097_152)),
    "QKV_Proj N(0, 0.02)": rng.normal(0.0, 0.02, 2_097_152),
    "Down_Proj (Student-t df=2.5)": rng.standard_t(2.5, 2_097_152) * 0.015,
    "ReLU_Sparse (55% zeros)": np.where(rng.random(2_097_152) < 0.55, 0.0, np.abs(rng.normal(0, 0.05, 2_097_152))),
    "AdamW_v (wide positive exp)": np.exp(rng.uniform(-16, -2, 2_097_152)),
}

print("\n[Unified-4K Per-Layer Pathology Breakdown (4.00 MiB BF16 each)]")
for name, arr in layers.items():
    bf = np.ascontiguousarray(f32_to_bf16(arr))
    ust = XenoUnifiedStats()
    p = f"/tmp/xeno_suite/layer_{name[:6]}.xfs".encode()
    fs.xenofs_pack_unified4k_bf16(p, bf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(bf), ctypes.byref(ust))
    pct = 100.0 * ust.total_cmp_bytes / ust.total_raw_bytes
    m0, m1, m2 = ust.counts_by_mode[0], ust.counts_by_mode[1], ust.counts_by_mode[2]
    print(f"  {name:32s} -> {pct:6.2f}% | Top7={m0:3d} v7={m1:3d} v6_tANS={m2:3d}")

# 3. Unified-4K on a real ELF binary viewed as uint16
libpy = "/usr/lib/python3.11/config-3.11-x86_64-linux-gnu/libpython3.11.so"
with open(libpy, "rb") as f:
    raw_bytes = f.read()
n_u16 = len(raw_bytes) // 2
u16_arr = np.frombuffer(raw_bytes[:n_u16*2], dtype=np.uint16).copy()
ust = XenoUnifiedStats()
fs.xenofs_pack_unified4k_bf16(b"/tmp/xeno_suite/libpython_raw.xfs", u16_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), n_u16, ctypes.byref(ust))
print(f"\n[Real Disk ELF libpython3.11.so ({len(raw_bytes)/(1024*1024):.2f} MiB) -> Unified-4K] {100.0*ust.total_cmp_bytes/ust.total_raw_bytes:.2f}% | Top7={ust.counts_by_mode[0]} v7={ust.counts_by_mode[1]} v6={ust.counts_by_mode[2]}")
