"""Safety checks for the local Deposit Mark review queue."""

import csv
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from bcrs_vision.mark_workbench import make_handler, prepare_queue, read_queue, validate_edit


class MarkWorkbenchTests(unittest.TestCase):
    def test_prepare_preserves_groups_and_strips_orientation_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            originals = root / "originals"
            originals.mkdir()
            source = originals / "one.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (80, 40), "red").save(source, exif=exif)
            intake = root / "intake.csv"
            with intake.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["filename", "drive_file_id", "physical_container_id", "session_id", "related_physical_container_ids", "split_group_id"])
                writer.writeheader()
                writer.writerow({"filename": "one.jpg", "drive_file_id": "drive-1", "physical_container_id": "ITEM-1", "session_id": "", "related_physical_container_ids": "ITEM-1|ITEM-2", "split_group_id": "ITEM-1+ITEM-2"})
            queue = root / "data/annotations/review.jsonl"
            records = prepare_queue(intake, originals, root / "data", queue)
            self.assertEqual((records[0]["width"], records[0]["height"]), (40, 80))
            self.assertEqual(records[0]["physical_container_id"], "ITEM-1")
            self.assertEqual(records[0]["physical_container_ids"], ["ITEM-1", "ITEM-2"])
            self.assertEqual(records[0]["split_group_id"], "ITEM-1+ITEM-2")
            with Image.open(root / "data" / records[0]["image_path"]) as cleaned:
                self.assertIsNone(cleaned.getexif().get(274))
            self.assertEqual(read_queue(queue), records)
            with self.assertRaises(FileExistsError):
                prepare_queue(intake, originals, root / "data", queue)

    def test_positive_boxes_and_negative_semantics(self):
        record = {"width": 100, "height": 80, "status": "pending", "boxes_xyxy": []}
        positive = validate_edit(record, {"status": "positive", "boxes_xyxy": [[10, 5, 40, 30], [50, 10, 90, 40]], "notes": "two marks"})
        self.assertEqual(len(positive["boxes_xyxy"]), 2)
        self.assertEqual(positive["review_status"], "reviewed")
        self.assertEqual(record["status"], "pending")
        with self.assertRaises(ValueError):
            validate_edit(record, {"status": "positive", "boxes_xyxy": [], "notes": ""})
        with self.assertRaises(ValueError):
            validate_edit(record, {"status": "negative", "boxes_xyxy": [[10, 5, 40, 30]], "notes": ""})
        with self.assertRaises(ValueError):
            validate_edit(record, {"status": "positive", "boxes_xyxy": [[10, 5, 101, 30]], "notes": ""})

    def test_saved_review_survives_server_reload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "interim/test.jpg"
            image.parent.mkdir()
            Image.new("RGB", (100, 80)).save(image)
            queue = root / "review.jsonl"
            queue.write_text(json.dumps({"image_id": "A", "image_path": "interim/test.jpg",
                                         "filename": "test.jpg", "physical_container_id": "ITEM-1",
                                         "width": 100, "height": 80, "status": "pending",
                                         "boxes_xyxy": [], "notes": ""}) + "\n")
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(queue, root))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                payload = json.dumps({"image_id": "A", "status": "positive",
                                      "boxes_xyxy": [[10, 5, 40, 30]], "notes": "clear mark"}).encode()
                request = Request(f"http://127.0.0.1:{server.server_port}/api/review", data=payload,
                                  headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request) as response:
                    self.assertEqual(response.status, 200)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            self.assertEqual(read_queue(queue)[0]["boxes_xyxy"], [[10.0, 5.0, 40.0, 30.0]])
            self.assertEqual(read_queue(queue)[0]["status"], "positive")


if __name__ == "__main__":
    unittest.main()
