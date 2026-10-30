from pathlib import Path
import tempfile
import unittest

from bcrs_vision.onnx_runtime import cpu_quota, onnx_weights


class CpuQuotaTest(unittest.TestCase):
    def quota(self, text: str | None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cpu.max"
            if text is not None:
                path.write_text(text)
            return cpu_quota(path)

    def test_fractional_quota_rounds_up_to_whole_cpus(self):
        self.assertEqual(self.quota("200000 100000\n"), 2)
        self.assertEqual(self.quota("150000 100000\n"), 2)
        self.assertEqual(self.quota("50000 100000\n"), 1)

    def test_unlimited_or_missing_quota_keeps_library_defaults(self):
        self.assertIsNone(self.quota("max 100000\n"))
        self.assertIsNone(self.quota(None))
        self.assertIsNone(self.quota("garbage"))


class OnnxWeightsTest(unittest.TestCase):
    def test_checkpoint_maps_to_its_export(self):
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "best.onnx"
            export.write_bytes(b"x")
            self.assertEqual(onnx_weights(Path(folder) / "best.pt"), export)
            self.assertEqual(onnx_weights(export), export)

    def test_missing_export_names_the_export_script(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "export_onnx.py"):
                onnx_weights(Path(folder) / "best.pt")


if __name__ == "__main__":
    unittest.main()
