import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from bcrs_vision.demo import apply_review, make_handler, preview_records, resolved_image_path


class DemoTests(unittest.TestCase):
    def test_review_decision_marks_record_or_flags_correction(self):
        records = [{"image_id": "IMG-1", "review_status": "first_pass_unreviewed"}]
        apply_review(records, "IMG-1", "approve", "looks right")
        self.assertEqual(records[0]["review_status"], "reviewed")
        self.assertEqual(records[0]["review"]["notes"], "looks right")
        apply_review(records, "IMG-1", "flag", "box misses cap")
        self.assertEqual(records[0]["review_status"], "needs_correction")

    def test_image_path_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                resolved_image_path(root, "../outside.jpg")
            with self.assertRaises(ValueError):
                resolved_image_path(root, r"..\outside.jpg")

    def test_rule_preview_is_explicitly_based_on_annotations(self):
        record = {
            "image_id": "IMG-1",
            "width": 100,
            "height": 100,
            "source_type": "team",
            "review_status": "first_pass_unreviewed",
            "objects": [{
                "annotation_id": "A-1",
                "container_id": "C01-001",
                "class_name": "plastic_bottle",
                "bbox_xyxy": [1, 2, 80, 90],
                "attributes": {
                    "deposit_mark_visibility": "not_detected",
                    "barcode_visibility": "not_detected",
                    "label_condition": "intact",
                    "deformation": "intact",
                    "liquid_evidence": "cannot_determine",
                },
            }],
        }
        preview = preview_records([record])[0]
        self.assertEqual(preview["review_status"], "first_pass_unreviewed")
        self.assertEqual(preview["objects"][0]["assessment"]["status"], "manual_check")

    def test_server_serves_preview_and_only_manifest_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_root = root / "data"
            image = images_root / "raw" / "C01" / "sample.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"image bytes")
            manifest = root / "sample.jsonl"
            manifest.write_text(
                '{"schema_version":"1.0","image_id":"IMG-1",'
                '"image_path":"raw/C01/sample.jpg","source_type":"team",'
                '"source_name":"test","collector_id":"C01","session_id":"C01-S01",'
                '"width":100,"height":100,"split":null,'
                '"capture":{"environment":"indoor","lighting":"bright",'
                '"background":"plain","composition":"negative","blur":"none",'
                '"glare":"none","device_model":"test"},'
                '"container_ids":[],"objects":[],"review_status":"first_pass_unreviewed"}\n',
                encoding="utf-8",
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(manifest, images_root))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base + "/api/records") as response:
                    self.assertIn(b"human_annotation_preview", response.read())
                with urlopen(base + "/images/IMG-1") as response:
                    self.assertEqual(response.read(), b"image bytes")
                with self.assertRaises(HTTPError) as context:
                    urlopen(base + "/images/unknown")
                self.assertEqual(context.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
