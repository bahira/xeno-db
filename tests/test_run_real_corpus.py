"""Stdlib-only regression tests for suite/run_real_corpus.py."""
from __future__ import annotations

import array
import ctypes
import importlib.util
import py_compile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_SCRIPT = ROOT / "suite" / "run_real_corpus.py"


def _load_corpus_module():
    spec = importlib.util.spec_from_file_location("run_real_corpus", CORPUS_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RunRealCorpusRegressionTests(unittest.TestCase):
    def test_no_dead_symbol_or_hardcoded_libpython311(self) -> None:
        text = CORPUS_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("xenofs_pack_unified4k_bf16", text)
        self.assertNotIn("/usr/lib/python3.11", text)
        self.assertNotIn("libxenofs.so", text)

    def test_py_compile_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(CORPUS_SCRIPT), cfile=str(Path(td) / "run_real_corpus.pyc"), doraise=True)

    def test_find_sample_binary_portable(self) -> None:
        mod = _load_corpus_module()
        found = mod.find_sample_binary()
        self.assertIsNotNone(found)
        assert found is not None
        self.assertTrue(found.is_file())

    def test_autobuild_libxenodb_xdb2_roundtrip_and_query(self) -> None:
        mod = _load_corpus_module()
        with tempfile.TemporaryDirectory(prefix="xeno_db_test_") as td:
            tmp_dir = Path(td)
            so_path = mod.build_libxenodb(tmp_dir)
            self.assertTrue(so_path.is_file())
            db = mod.load_libxenodb(so_path)

            # 0x3F80 = 1.0f, 0x4000 = 2.0f, 0x4040 = 3.0f, 0x3F00 = 0.5f (BF16)
            pattern = [0x3F00, 0x3F80, 0x4000, 0x4040]
            data = array.array("H", pattern * 1025)  # 4100 rows (> 1 tile of 4096)
            buf = (ctypes.c_uint16 * len(data)).from_buffer(data)
            out_path = str(tmp_dir / "sample.xenodb").encode("utf-8")

            rc = db.xenodb_write_bf16(out_path, buf, len(data))
            self.assertEqual(rc, 0)

            out = array.array("H", [0] * len(data))
            out_buf = (ctypes.c_uint16 * len(out)).from_buffer(out)
            out_rows = ctypes.c_size_t(0)
            rc = db.xenodb_read_all_bf16(out_path, out_buf, len(out), ctypes.byref(out_rows))
            self.assertEqual(rc, 0)
            self.assertEqual(out_rows.value, len(data))
            self.assertEqual(data, out)

            st = mod.XenoDbStats()
            rc = db.xenodb_query_ge(out_path, ctypes.c_float(2.0), ctypes.byref(st))
            self.assertEqual(rc, 0)
            self.assertEqual(st.count, 2050)
            self.assertAlmostEqual(st.sum, 1025 * (2.0 + 3.0), places=6)
            self.assertEqual(st.tiles_total, 2)


if __name__ == "__main__":
    unittest.main()
