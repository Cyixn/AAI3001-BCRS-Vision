import tempfile
import unittest
from pathlib import Path

from bcrs_vision.data.intake import inventory_images


class IntakeTests(unittest.TestCase):
    def test_grouped_and_ungrouped_photos_are_not_assumed_labelled(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            grouped = raw / "C01" / "C01-S01" / "C01-001" / "front.jpg"
            ungrouped = raw / "C02" / "C02-S01" / "other.jpg"
            grouped.parent.mkdir(parents=True)
            ungrouped.parent.mkdir(parents=True)
            grouped.write_bytes(b"front")
            ungrouped.write_bytes(b"other")

            rows = inventory_images(raw)

            self.assertEqual([row["image_path"] for row in rows], [
                "raw/C01/C01-S01/C01-001/front.jpg",
                "raw/C02/C02-S01/other.jpg",
            ])
            self.assertEqual(rows[0]["intake_status"], "ready_for_annotation")
            self.assertEqual(rows[1]["intake_status"], "needs_container_id")
            self.assertEqual(rows[1]["container_id"], "")
            self.assertEqual(len(rows[0]["sha256"]), 64)

    def test_identical_bytes_are_flagged_for_review(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            for name in ("a.jpg", "b.jpg"):
                path = raw / "C01" / "C01-S01" / "C01-001" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"same")

            rows = inventory_images(raw)

            self.assertEqual(rows[0]["intake_status"], "ready_for_annotation")
            self.assertEqual(rows[1]["intake_status"], "duplicate_bytes_review")

    def test_unknown_structure_is_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            path = raw / "unassigned" / "photo.jpeg"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"image")

            rows = inventory_images(raw)

            self.assertEqual(rows[0]["intake_status"], "needs_structure_review")
            self.assertEqual(rows[0]["collector_id"], "")


if __name__ == "__main__":
    unittest.main()
