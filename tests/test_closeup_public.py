from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from index_public_closeup import index_drinking_waste  # noqa: E402


class PublicIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for folder in ("AluCan", "PET", "Glass", "HDPEM"):
            (self.root / folder).mkdir()
            Image.new("RGB", (8, 8)).save(self.root / folder / f"{folder}1.jpg")

    def tearDown(self):
        self.tmp.cleanup()

    def test_public_mapping_drops_glass_and_hdpe(self):
        labels = sorted(r["label"] for r in index_drinking_waste(self.root, "CC BY-SA 4.0")["records"])
        self.assertEqual(labels, ["metal_can", "plastic_bottle"])

    def test_public_records_are_train_only(self):
        manifest = index_drinking_waste(self.root, "CC BY-SA 4.0")
        self.assertEqual({r["split"] for r in manifest["records"]}, {"train"})
        self.assertEqual(manifest["license"], "CC BY-SA 4.0")
        self.assertTrue(all(len(r["sha256"]) == 64 for r in manifest["records"]))

    def test_public_paths_load_from_any_images_root(self):
        import os
        from bcrs_vision.closeup_data import CloseupDataset, public_records
        cwd = os.getcwd()
        try:
            os.chdir(self.root.parent)
            manifest = index_drinking_waste(Path(self.root.name), "CC0")
        finally:
            os.chdir(cwd)
        records = public_records(manifest)
        image, label = CloseupDataset(records, Path("data"), training=False)[0]
        self.assertEqual(tuple(image.shape), (3, 224, 224))


if __name__ == "__main__":
    unittest.main()
