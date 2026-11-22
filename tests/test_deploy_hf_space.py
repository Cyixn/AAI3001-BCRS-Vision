import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deploy_hf_space import CAN_MODEL_PATH, SHARED_SHAPE_PATH,onnx_exports, stage, verified_models  # noqa: E402


class VerifiedModelsTest(unittest.TestCase):
    def write_manifest(self, root: Path, data: bytes, recorded: bytes) -> Path:
        (root / "model.pt").write_bytes(data)
        manifest = root / "runtime-models.json"
        manifest.write_text(json.dumps({"models": [
            {"path": "model.pt", "sha256": hashlib.sha256(recorded).hexdigest()}]}), encoding="utf-8")
        return manifest

    def test_matching_model_is_returned(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.write_manifest(root, b"weights", b"weights")
            self.assertEqual(verified_models(manifest, root), [root / "model.pt"])

    def test_changed_model_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.write_manifest(root, b"weights", b"other")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verified_models(manifest, root)


class OnnxExportsTest(unittest.TestCase):
    def test_exports_sit_beside_pytorch_checkpoints_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("model.pt", "model.onnx", "face.onnx"):
                (root / name).write_bytes(b"x")
            self.assertEqual(onnx_exports([root / "model.pt", root / "face.onnx"]), [root / "model.onnx"])

    def test_missing_export_names_the_export_script(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "export_onnx.py"):
                onnx_exports([Path(folder) / "model.pt"])


class StageTest(unittest.TestCase):
    def test_space_contains_app_models_and_docker_files_only(self):
        with tempfile.TemporaryDirectory() as folder:
            files = stage(Path(folder), onnx=False)
        self.assertIn("Dockerfile", files)
        self.assertIn("README.md", files)
        self.assertIn("configs/runtime-models.json", files)
        self.assertIn("src/bcrs_vision/detector_app.py", files)
        self.assertIn("runs/detect/mix25negreal-s-seed3003/weights/best.pt", files)
        self.assertNotIn(CAN_MODEL_PATH.as_posix(), files)
        self.assertFalse(any("__pycache__" in name or name.startswith(("data/", "tests/", "docs/"))
                             for name in files))

    def test_optional_can_checkpoint_and_export_are_staged_at_runtime_lookup_path(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'configs').mkdir()
            (root / 'configs/runtime-models.json').write_text('{"models": []}')
            (root / 'src/bcrs_vision').mkdir(parents=True)
            can = root / 'custom-can.pt'; can.write_bytes(b'can checkpoint')
            can.with_suffix('.onnx').write_bytes(b'can export')
            target = root / 'stage'; target.mkdir()
            with patch('deploy_hf_space.onnx_exports', wraps=onnx_exports) as exports:
                files = stage(target, root=root, can_condition_weights=can)
            self.assertIn(CAN_MODEL_PATH.as_posix(), files)
            self.assertIn(CAN_MODEL_PATH.with_suffix('.onnx').as_posix(), files)
            self.assertEqual((target / CAN_MODEL_PATH).read_bytes(), b'can checkpoint')
            self.assertEqual((target / CAN_MODEL_PATH.with_suffix('.onnx')).read_bytes(), b'can export')
            exports.assert_any_call([can])

    def test_optional_shared_shape_checkpoint_is_staged_where_the_scanner_looks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'configs').mkdir()
            (root / 'configs/runtime-models.json').write_text('{"models": []}')
            (root / 'src/bcrs_vision').mkdir(parents=True)
            shared = root / 'shared.pt'; shared.write_bytes(b'shared checkpoint')
            shared.with_suffix('.onnx').write_bytes(b'shared export')
            target = root / 'stage'; target.mkdir()
            files = stage(target, root=root, shared_condition_weights=shared)
            self.assertEqual(SHARED_SHAPE_PATH.as_posix(), 'runs/condition/shape-shared-v2/best.pt')
            self.assertEqual((target / SHARED_SHAPE_PATH).read_bytes(), b'shared checkpoint')
            self.assertEqual((target / SHARED_SHAPE_PATH.with_suffix('.onnx')).read_bytes(), b'shared export')
            self.assertNotIn(CAN_MODEL_PATH.as_posix(), files)

    def test_box_check_runs_in_pytorch_so_only_detectors_need_an_onnx_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'configs').mkdir()
            (root / 'src/bcrs_vision').mkdir(parents=True)
            entries = []
            for role, name in (('container', 'det.pt'), ('box_type', 'check.pt')):
                (root / name).write_bytes(name.encode())
                entries.append({'role': role, 'path': name, 'sha256': hashlib.sha256(name.encode()).hexdigest()})
            (root / 'det.onnx').write_bytes(b'export')
            (root / 'configs/runtime-models.json').write_text(json.dumps({'models': entries}))
            target = root / 'stage'; target.mkdir()
            files = stage(target, root=root)
        self.assertIn('check.pt', files)
        self.assertIn('det.onnx', files)
        self.assertNotIn('check.onnx', files)

    def test_optional_can_without_export_fails_before_staging(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); can = root / 'can.pt'; can.write_bytes(b'can')
            with self.assertRaisesRegex(FileNotFoundError, 'export_onnx.py'):
                stage(root / 'stage', can_condition_weights=can)


if __name__ == "__main__":
    unittest.main()
