import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from bcrs_vision.multi_box_workbench import load_queue, make_handler, save_review, validate_review


def draft_dataset(root: Path) -> Path:
    """Two drafts: a test photo with a guessed class on its second box, and a train photo."""
    draft = root / "draft"
    for split, name in (("test", "F1-1"), ("train", "S1-A-1")):
        (draft / "images" / split).mkdir(parents=True)
        (draft / "labels" / split).mkdir(parents=True)
        Image.new("RGB", (200, 100)).save(draft / "images" / split / f"{name}.jpg")
    (draft / "labels/test/F1-1.txt").write_text("0 0.250000 0.500000 0.100000 0.400000\n"
                                                "1 0.750000 0.500000 0.200000 0.600000\n")
    (draft / "labels/train/S1-A-1.txt").write_text("")
    (draft / "review.json").write_text(json.dumps({"images": {
        "test/F1-1": {"class_guessed_lines": [2]}, "train/S1-A-1": {"class_guessed_lines": []}}}))
    return draft


class LoadQueueTest(unittest.TestCase):
    def test_drafts_load_in_pixels_with_guessed_classes_flagged_and_test_photos_first(self):
        with tempfile.TemporaryDirectory() as folder:
            draft = draft_dataset(Path(folder))
            records = load_queue(draft, Path(folder) / "reviewed")
        self.assertEqual([r["id"] for r in records], ["test/F1-1", "train/S1-A-1"])
        first = records[0]
        self.assertEqual((first["status"], first["width"], first["height"]), ("draft", 200, 100))
        self.assertEqual(first["boxes"], [
            {"class_name": "plastic_bottle", "bbox_xyxy": [40.0, 30.0, 60.0, 70.0], "guessed": False},
            {"class_name": "metal_can", "bbox_xyxy": [130.0, 20.0, 170.0, 80.0], "guessed": True}])


class ValidateReviewTest(unittest.TestCase):
    record = {"width": 200, "height": 100}

    def test_checked_boxes_are_rounded_and_kept_in_order(self):
        boxes = validate_review(self.record, {"status": "checked", "boxes": [
            {"class_name": "metal_can", "bbox_xyxy": [10.04, 5, 30, 50.26]}]})
        self.assertEqual(boxes, [{"class_name": "metal_can", "bbox_xyxy": [10.0, 5.0, 30.0, 50.3]}])

    def test_rejects_unknown_class_box_outside_image_and_bad_status(self):
        for payload in ({"status": "checked", "boxes": [{"class_name": "glass", "bbox_xyxy": [0, 0, 10, 10]}]},
                        {"status": "checked", "boxes": [{"class_name": "metal_can", "bbox_xyxy": [0, 0, 210, 10]}]},
                        {"status": "checked", "boxes": [{"class_name": "metal_can", "bbox_xyxy": [10, 0, 10, 10]}]},
                        {"status": "done", "boxes": []}):
            with self.assertRaises(ValueError):
                validate_review(self.record, payload)

    def test_hand_box_is_saved_as_class_two(self):
        with tempfile.TemporaryDirectory() as folder:
            record = load_queue(draft_dataset(Path(folder)), Path(folder) / "reviewed")[1]
            boxes = validate_review(record, {"status": "checked", "boxes": [
                {"class_name": "hand", "bbox_xyxy": [0, 0, 100, 50]}]})
            save_review(Path(folder) / "reviewed", record, boxes, status="checked", note="")
            label = (Path(folder) / "reviewed/labels/train/S1-A-1.txt").read_text()
        self.assertEqual(label, "2 0.250000 0.250000 0.500000 0.500000\n")

    def test_skip_needs_no_boxes(self):
        self.assertEqual(validate_review(self.record, {"status": "skip", "boxes": [{"junk": 1}]}), [])


class SaveReviewTest(unittest.TestCase):
    def test_checked_photo_becomes_a_yolo_test_item_and_reloads_as_reviewed(self):
        with tempfile.TemporaryDirectory() as folder:
            draft, reviewed = draft_dataset(Path(folder)), Path(folder) / "reviewed"
            record = load_queue(draft, reviewed)[0]
            save_review(reviewed, record, [{"class_name": "metal_can", "bbox_xyxy": [40.0, 30.0, 60.0, 70.0]}],
                        status="checked", note="pile at back")
            self.assertEqual((reviewed / "labels/test/F1-1.txt").read_text(),
                             "1 0.250000 0.500000 0.100000 0.400000\n")
            self.assertTrue((reviewed / "images/test/F1-1.jpg").is_file())
            self.assertIn("test: images/test", (reviewed / "dataset.yaml").read_text())
            self.assertEqual(len((draft / "labels/test/F1-1.txt").read_text().splitlines()), 2)  # draft untouched
            again = load_queue(draft, reviewed)[0]
        self.assertEqual((again["status"], again["note"]), ("checked", "pile at back"))
        self.assertEqual(again["boxes"], [{"class_name": "metal_can", "bbox_xyxy": [40.0, 30.0, 60.0, 70.0],
                                           "guessed": False}])

    def test_skipped_photo_leaves_the_reviewed_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            draft, reviewed = draft_dataset(Path(folder)), Path(folder) / "reviewed"
            record = load_queue(draft, reviewed)[0]
            save_review(reviewed, record, [], status="checked", note="")
            save_review(reviewed, record, [], status="skip", note="blurred")
            self.assertFalse((reviewed / "labels/test/F1-1.txt").exists())
            self.assertFalse((reviewed / "images/test/F1-1.jpg").exists())
            self.assertEqual(load_queue(draft, reviewed)[0]["status"], "skip")


class ServerTest(unittest.TestCase):
    def test_review_round_trip_over_http(self):
        with tempfile.TemporaryDirectory() as folder:
            draft, reviewed = draft_dataset(Path(folder)), Path(folder) / "reviewed"
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(draft, reviewed))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                def post(body):
                    return urlopen(Request(base + "/api/review", data=json.dumps(body).encode(), method="POST",
                                           headers={"Content-Type": "application/json"}))
                post({"id": "test/F1-1", "status": "checked", "note": "",
                      "boxes": [{"class_name": "plastic_bottle", "bbox_xyxy": [1, 2, 30, 40]}]})
                records = json.load(urlopen(base + "/api/records"))["records"]
                self.assertEqual(records[0]["status"], "checked")
                self.assertEqual(urlopen(base + "/images/test/F1-1").headers["Content-Type"], "image/jpeg")
                with self.assertRaises(HTTPError):
                    post({"id": "test/../../etc", "status": "skip", "boxes": []})
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
