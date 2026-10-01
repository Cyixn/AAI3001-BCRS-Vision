import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from bcrs_vision.annotation_workbench import make_handler, seed_batch, validate_edit


class AnnotationWorkbenchTests(unittest.TestCase):
    def test_seed_keeps_pilot_reference_and_does_not_overwrite_reviews(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "data" / "interim" / "c04-drive"
            folder.mkdir(parents=True)
            for name in ("Milo FRONT.jpg", "Milo BARCODE.jpg"):
                Image.new("RGB", (100, 80)).save(folder / name)
            pilot = root / "pilot.jsonl"
            pilot.write_text(json.dumps({
                "collector_id": "C04", "image_id": "C04-P50-01",
                "image_path": "interim/pilot50/C04/Milo FRONT.jpg", "width": 100, "height": 80,
                "session_id": "C04-S01", "objects": [{"class_name": "plastic_bottle",
                "container_id": "C04-002", "bbox_xyxy": [10, 5, 90, 75],
                "attributes": {"deformation": "intact"}}]
            }) + "\n")
            output = root / "draft.jsonl"
            records = seed_batch(folder, output, pilot)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["status"], "pilot_reviewed")
            self.assertEqual(records[0]["class_name"], "plastic_bottle")
            self.assertIsNone(records[0]["session_id"])
            self.assertRaises(FileExistsError, seed_batch, folder, output, pilot)

    def test_edit_checks_box_and_keeps_pilot_read_only(self):
        record = {"status": "pending", "width": 100, "height": 80}
        payload = {"status": "checked", "class_name": "metal_can",
                   "bbox_xyxy": [10, 5, 80, 70], "attributes": {"truncated": True},
                   "notes": "partial view"}
        edited = validate_edit(record, payload)
        self.assertEqual(edited["box_origin"], "human_checked")
        self.assertEqual(edited["bbox_xyxy"], [10.0, 5.0, 80.0, 70.0])
        self.assertRaises(ValueError, validate_edit, record, {**payload, "bbox_xyxy": [0, 0, 120, 80]})
        self.assertRaises(ValueError, validate_edit, {**record, "status": "pilot_reviewed"}, payload)

    def test_server_rejects_missing_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            queue = root / "draft.jsonl"
            queue.write_text(json.dumps({"image_id": "X", "image_path": "interim/missing.jpg"}) + "\n")
            with self.assertRaises(FileNotFoundError):
                make_handler(queue, root)

    def test_saved_check_survives_server_reload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "interim"
            folder.mkdir()
            Image.new("RGB", (100, 80)).save(folder / "photo.jpg")
            queue = root / "draft.jsonl"
            queue.write_text(json.dumps({"image_id": "X", "image_path": "interim/photo.jpg",
                                         "status": "pending", "width": 100, "height": 80}) + "\n")
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(queue, root))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                payload = json.dumps({"image_id": "X", "status": "checked",
                                      "class_name": "metal_can", "bbox_xyxy": [5, 5, 90, 70],
                                      "attributes": {"occlusion": "partial"}, "notes": "okay"}).encode()
                request = Request(f"http://127.0.0.1:{server.server_port}/api/annotation",
                                  data=payload, headers={"Content-Type": "application/json"})
                with urlopen(request) as response:
                    self.assertEqual(json.load(response)["status"], "checked")
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            reloaded = json.loads(queue.read_text().splitlines()[0])
            self.assertEqual(reloaded["class_name"], "metal_can")
            self.assertEqual(reloaded["bbox_xyxy"], [5.0, 5.0, 90.0, 70.0])


if __name__ == "__main__":
    unittest.main()
