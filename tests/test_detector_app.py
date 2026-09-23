import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bcrs_vision.detector_app import make_handler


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
            }],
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
            self.assertIn(b"Capture &amp; detect", response.read())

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
        self.assertEqual(self.detector.last_image, b"fake jpeg bytes")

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
