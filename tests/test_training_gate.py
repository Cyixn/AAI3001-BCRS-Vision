import unittest

from bcrs_vision.data.cli import _require_reviewed


class TrainingGateTests(unittest.TestCase):
    def test_unreviewed_annotations_cannot_be_split_or_exported(self):
        with self.assertRaisesRegex(ValueError, "not marked reviewed"):
            _require_reviewed([
                {"image_id": "A", "review_status": "first_pass_unreviewed"},
                {"image_id": "B"},
            ])

    def test_reviewed_annotations_can_proceed(self):
        _require_reviewed([{"image_id": "A", "review_status": "reviewed"}])


if __name__ == "__main__":
    unittest.main()
