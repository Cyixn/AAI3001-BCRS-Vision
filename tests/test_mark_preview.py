"""The experimental preview serves boxes without changing the scanner API."""

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

from bcrs_vision.mark_preview import make_handler, unrotate_box


class FakePreview:
    name = "mark-test.pt"
    confidence = 0.25

    def predict(self, content):
        if content != b"image bytes":
            raise ValueError("unexpected image")
        return {"width": 100, "height": 80, "inference_ms": 1.0,
                "marks": [{"bbox_xyxy": [10, 20, 30, 40], "confidence": 0.8}]}


class MarkPreviewTests(unittest.TestCase):
    def test_rotated_boxes_map_back_to_camera_coordinates(self):
        original = [100, 30, 200, 80]
        self.assertEqual(unrotate_box([30, 440, 80, 540], 90, 640, 480), original)
        self.assertEqual(unrotate_box([400, 100, 450, 200], 270, 640, 480), original)

    def test_health_page_and_mark_boxes(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakePreview()))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/api/health") as response:
                self.assertEqual(json.load(response)["model"], "mark-test.pt")
            with urlopen(base + "/") as response:
                self.assertIn(b"experimental preview", response.read())
            request = Request(base + "/api/mark-preview", data=b"image bytes",
                              headers={"Content-Type": "image/jpeg"}, method="POST")
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["marks"][0]["bbox_xyxy"], [10, 20, 30, 40])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
