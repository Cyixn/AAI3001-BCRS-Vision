import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bcrs_vision.detector_app import _average_hash, make_handler


class FakeDetector:
    model_name = "fake.pt"

    def predict(self, image_bytes):
        self.last_image = image_bytes
        return {
            "width": 100,
            "height": 200,
            "inference_ms": 4.2,
            "detections": [{
                "class_id": 1,
                "class_name": "metal_can",
                "confidence": 0.91,
                "bbox_xyxy": [10, 20, 80, 190],
                "appearance_hash": "0123456789abcdef",
            }],
            "frame_quality": {"usable": True, "blur_score": 99.0, "brightness": 128.0, "reasons": []},
            "barcodes": [],
        }


class DetectorAppTests(unittest.TestCase):
    def setUp(self):
        self.detector = FakeDetector()
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, max_upload_bytes=1024)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_health_and_detector_page_are_served(self):
        with urlopen(self.base + "/api/health") as response:
            self.assertEqual(json.load(response)["model"], "fake.pt")
        with urlopen(self.base + "/") as response:
            page = response.read()
            self.assertIn(b"Start live scan", page)
            self.assertIn(b"Evidence checklist", page)
            self.assertIn(b"Volume from 150 ml to 3 L", page)
            self.assertIn(b"Capture high-resolution still", page)

    def test_raw_image_upload_returns_detections(self):
        request = Request(
            self.base + "/api/detect",
            data=b"fake jpeg bytes",
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        self.assertEqual(result["detections"][0]["class_name"], "metal_can")
        self.assertEqual(result["detections"][0]["appearance_hash"], "0123456789abcdef")
        self.assertTrue(result["frame_quality"]["usable"])
        self.assertEqual(self.detector.last_image, b"fake jpeg bytes")

    def test_average_hash_is_stable_and_compact(self):
        from PIL import Image

        image = Image.new("RGB", (20, 10), color=(80, 120, 160))
        first = _average_hash(image)
        self.assertEqual(first, _average_hash(image.copy()))
        self.assertEqual(len(first), 16)

    def test_wrong_content_type_is_rejected(self):
        request = Request(
            self.base + "/api/detect",
            data=b"text",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as context:
            urlopen(request)
        self.assertEqual(context.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
