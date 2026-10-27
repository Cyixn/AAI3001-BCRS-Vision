from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from draft_product_catalog import group_by_barcode, reviewed_classes  # noqa: E402


def read(barcode, path, reviewed=None):
    return {"barcode": barcode, "image_path": path, "reviewed_class": reviewed}


class GroupByBarcodeTest(unittest.TestCase):
    def test_two_photos_of_one_code_merge(self):
        drafts = group_by_barcode([read("9556001330994", "a.jpg", "plastic_bottle"),
                                   read("9556001330994", "b.jpg", "plastic_bottle")])
        self.assertEqual(list(drafts), ["9556001330994"])
        draft = drafts["9556001330994"]
        self.assertEqual(draft["evidence_images"], ["a.jpg", "b.jpg"])
        self.assertEqual(draft["container_class"], "plastic_bottle")
        self.assertEqual(draft["status"], "draft")
        self.assertIsNone(draft["name"])
        self.assertIsNone(draft["volume_ml"])

    def test_evidence_is_capped_at_four(self):
        drafts = group_by_barcode([read("12345678", f"{i}.jpg") for i in range(6)])
        self.assertEqual(len(drafts["12345678"]["evidence_images"]), 4)

    def test_two_reviewed_classes_is_a_conflict(self):
        draft = group_by_barcode([read("12345678", "a.jpg", "plastic_bottle"),
                                  read("12345678", "b.jpg", "metal_can")])["12345678"]
        self.assertEqual(draft["status"], "conflict")
        self.assertIsNone(draft["container_class"])
        self.assertEqual(draft["reviewed_classes"], ["metal_can", "plastic_bottle"])

    def test_unreviewed_only_has_no_class(self):
        draft = group_by_barcode([read("12345678", "a.jpg")])["12345678"]
        self.assertIsNone(draft["container_class"])
        self.assertEqual(draft["status"], "draft")
        self.assertEqual(draft["reviewed_classes"], [])

    def test_codes_outside_8_to_14_digits_are_dropped(self):
        drafts = group_by_barcode([read("1234567", "a.jpg"), read("123456789012345", "b.jpg"),
                                   read("12345678", "c.jpg")])
        self.assertEqual(list(drafts), ["12345678"])


class ReviewedClassesTest(unittest.TestCase):
    def test_only_checked_queue_rows_and_single_class_reviewed_photos_count(self):
        queues = [[{"image_path": "interim/a.jpg", "class_name": "metal_can", "status": "checked"},
                   {"image_path": "interim/b.jpg", "class_name": "metal_can", "status": "skip"}]]
        reviewed = [{"image_path": "interim/c.jpg", "review_status": "reviewed",
                     "objects": [{"class_name": "plastic_bottle"}]},
                    {"image_path": "interim/d.jpg", "review_status": "reviewed",
                     "objects": [{"class_name": "plastic_bottle"}, {"class_name": "metal_can"}]}]
        self.assertEqual(reviewed_classes(queues, reviewed),
                         {"interim/a.jpg": "metal_can", "interim/c.jpg": "plastic_bottle"})


if __name__ == "__main__":
    unittest.main()
