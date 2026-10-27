from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_container_scanner import match_image  # noqa: E402


class MatchImageTest(unittest.TestCase):
    def test_match_image_counts_per_class(self):
        truths = [("metal_can", [0, 0, 10, 20]), ("plastic_bottle", [50, 0, 60, 40])]
        detections = [{"class_name": "metal_can", "bbox_xyxy": [0, 0, 10, 16]},          # IoU 0.8
                      {"class_name": "plastic_bottle", "bbox_xyxy": [0, 0, 10, 18]}]     # bottle over the can
        result = match_image(truths, detections)
        self.assertEqual(result["correct_by_class"], {"plastic_bottle": 0, "metal_can": 1})
        self.assertEqual(result["truth_by_class"], {"plastic_bottle": 1, "metal_can": 1})
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["extra"], 1)


if __name__ == "__main__":
    unittest.main()
