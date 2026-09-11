import copy
import unittest

from bcrs_vision.data.validation import validate_manifest


def valid_record(image_id="IMG-001", session_id="S01", container_id="C01"):
    return {
        "schema_version": "1.0",
        "image_id": image_id,
        "image_path": f"raw/{image_id}.jpg",
        "source_type": "team",
        "source_name": "pilot",
        "collector_id": "P01",
        "session_id": session_id,
        "width": 100,
        "height": 200,
        "split": None,
        "capture": {
            "environment": "indoor",
            "lighting": "bright",
            "background": "plain",
            "composition": "single",
            "blur": "none",
            "glare": "none",
            "device_model": "test phone",
        },
        "container_ids": [container_id],
        "objects": [
            {
                "annotation_id": f"{image_id}-O1",
                "container_id": container_id,
                "class_name": "plastic_bottle",
                "bbox_xyxy": [10, 20, 90, 180],
                "attributes": {
                    "deposit_mark_visibility": "visible",
                    "barcode_visibility": "clear",
                    "label_condition": "intact",
                    "deformation": "intact",
                    "liquid_evidence": "none_visible",
                    "occlusion": "none",
                    "truncated": False,
                },
                "rvm_outcome": "not_tested",
            }
        ],
    }


class ValidationTests(unittest.TestCase):
    def test_valid_record_has_no_issues(self):
        self.assertEqual(validate_manifest([valid_record()]), [])

    def test_bbox_outside_image_is_rejected(self):
        record = valid_record()
        record["objects"][0]["bbox_xyxy"] = [0, 0, 101, 200]
        messages = [issue.message for issue in validate_manifest([record])]
        self.assertIn("bbox_xyxy extends beyond the image", messages)

    def test_container_leakage_is_rejected(self):
        first = valid_record("IMG-001", "S01", "C01")
        second = valid_record("IMG-002", "S02", "C01")
        first["split"], second["split"] = "train", "test"
        messages = [issue.message for issue in validate_manifest([first, second])]
        self.assertTrue(any("leaks across splits" in message for message in messages))

    def test_external_record_requires_provenance(self):
        record = copy.deepcopy(valid_record())
        record["source_type"] = "external"
        messages = [issue.message for issue in validate_manifest([record])]
        self.assertIn("external records require provenance_id", messages)

    def test_malformed_container_ids_are_reported_without_crashing(self):
        record = valid_record()
        record["container_ids"] = [{"unexpected": "object"}]
        messages = [issue.message for issue in validate_manifest([record])]
        self.assertIn("container_ids must contain non-empty strings", messages)


if __name__ == "__main__":
    unittest.main()
