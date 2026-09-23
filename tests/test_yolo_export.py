import tempfile
import unittest
from pathlib import Path

from bcrs_vision.data.yolo import export_yolo_dataset


class YoloExportTests(unittest.TestCase):
    def test_writes_normalised_label_and_dataset_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "raw" / "sample.jpg"
            source.parent.mkdir()
            source.write_bytes(b"test image placeholder")
            records = [
                {
                    "image_id": "IMG-1",
                    "image_path": "raw/sample.jpg",
                    "width": 100,
                    "height": 200,
                    "split": "train",
                    "objects": [
                        {"class_name": "plastic_bottle", "bbox_xyxy": [10, 20, 90, 180]}
                    ],
                }
            ]
            output = root / "export"
            export_yolo_dataset(records, root, output)
            label = (output / "labels" / "train" / "IMG-1.txt").read_text()
            self.assertEqual(label, "0 0.50000000 0.50000000 0.80000000 0.80000000\n")
            self.assertTrue((output / "images" / "train" / "IMG-1.jpg").is_file())
            config = (output / "dataset.yaml").read_text()
            self.assertIn(f"path: {output.resolve().as_posix()}\n", config)


if __name__ == "__main__":
    unittest.main()
