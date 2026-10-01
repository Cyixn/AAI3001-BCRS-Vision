"""Close-up views of one physical container must stay in one split."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from bcrs_vision.data.mark_closeups import export_closeup_dataset


class MarkCloseupTests(unittest.TestCase):
    def test_repeated_views_and_negative_side_share_heldout_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            boxes = {}
            for split in ("train", "val", "test"):
                image_id = f"pilot-{split}"
                Image.new("RGB", (40, 30)).save(root / f"{image_id}.jpg")
                records.append({
                    "image_id": image_id, "image_path": f"{image_id}.jpg",
                    "width": 40, "height": 30, "container_ids": [image_id],
                    "split": split,
                    "objects": [{"attributes": {"deposit_mark_visibility": "visible"}}],
                })
                boxes[image_id] = [10, 5, 20, 15]
            pilot = root / "pilot.jsonl"
            pilot.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            old_boxes = root / "boxes.json"
            old_boxes.write_text(json.dumps({
                "status": "assistant_provisional_not_reviewed", "boxes": boxes,
            }), encoding="utf-8")

            closeups = []
            for idx, (group, status) in enumerate((
                ("DM-001", "positive"), ("DM-001", "negative"),
                ("DM-009", "positive"), ("DM-002", "positive"),
            )):
                Image.new("RGB", (40, 30)).save(root / f"new-{idx}.jpg")
                closeups.append({
                    "image_id": f"new-{idx}", "source_drive_id": f"drive-{idx}",
                    "image_path": f"new-{idx}.jpg", "width": 40, "height": 30,
                    "split_group_id": group, "physical_container_ids": [group], "status": status,
                    "boxes_xyxy": [[10, 5, 20, 15]] if status == "positive" else [],
                })
            review = root / "review.jsonl"
            review.write_text("\n".join(json.dumps(row) for row in closeups), encoding="utf-8")
            output = root / "out"
            summary = export_closeup_dataset(pilot, old_boxes, root, review, output)

            self.assertEqual(summary["train"]["images"], 2)
            self.assertEqual(summary["val"]["images"], 2)
            self.assertEqual(summary["test"]["images"], 3)
            self.assertTrue((output / "images/test/closeup-new-0.jpg").is_file())
            self.assertTrue((output / "images/test/closeup-new-1.jpg").is_file())
            self.assertEqual((output / "labels/test/closeup-new-1.txt").read_text(), "")
