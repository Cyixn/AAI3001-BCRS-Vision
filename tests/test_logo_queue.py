from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seed_logo_closeup_queue import SKIP_NOTE, build_logo_queue  # noqa: E402

from bcrs_vision.grounding_labels import pick_held_box


def box(xyxy, class_name="metal_can", score=0.6):
    return {"bbox_xyxy": xyxy, "phrase": "can", "class_name": class_name, "score": score}


class PickTest(unittest.TestCase):
    def test_pick_prefers_large_central_box(self):
        boxes = [box([45, 45, 55, 55]), box([0, 0, 40, 60]), box([25, 10, 75, 90])]
        self.assertEqual(pick_held_box(boxes, 100, 100), 2)
        self.assertIsNone(pick_held_box([], 100, 100))


class QueueTest(unittest.TestCase):
    def photo(self, name, group, barcode=None):
        return {"path": Path("C:/data/interim/logo") / name, "group": group, "group_source": "time_burst",
                "barcode": barcode, "width": 100, "height": 100}

    def test_queue_drops_test_barcode_groups(self):
        photos = [self.photo("a.jpg", "BCR-t001"), self.photo("b.jpg", "BCR-t002", "123"),
                  self.photo("c.jpg", "BCR-t002"), self.photo("d.jpg", "BCR-t003")]
        detections = {"interim/logo/a.jpg": {"boxes": [box([20, 20, 80, 80], "plastic_bottle")]},
                      "interim/logo/b.jpg": {"boxes": [box([20, 20, 80, 80])]},
                      "interim/logo/c.jpg": {"boxes": [box([20, 20, 80, 80])]},
                      "interim/logo/d.jpg": {"boxes": []}}
        rows = build_logo_queue(photos, detections, {"123"}, Path("C:/data"))
        self.assertEqual({r["group"] for r in rows}, {"BCR-t001", "BCR-t003"})
        empty = next(r for r in rows if r["group"] == "BCR-t003")
        self.assertIsNone(empty["bbox_xyxy"])
        self.assertIsNone(empty["class_name"])
        self.assertEqual(empty["box_origin"], "none")
        full = next(r for r in rows if r["group"] == "BCR-t001")
        self.assertEqual(full["class_name"], "plastic_bottle")
        self.assertEqual(full["bbox_xyxy"], [20, 20, 80, 80])
        self.assertEqual(full["box_origin"], "grounding_dino")
        self.assertEqual(full["status"], "pending")
        self.assertEqual(full["image_path"], "interim/logo/a.jpg")
        self.assertTrue(all(r["notes"].startswith(SKIP_NOTE) for r in rows))
        self.assertEqual(len({r["image_id"] for r in rows}), len(rows))


if __name__ == "__main__":
    unittest.main()
