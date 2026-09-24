import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bcrs_vision.detector_app import _analyse_frame, _average_hash, make_handler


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
            "barcodes": [{"value": "9551234567890", "type": "EAN_13", "bbox_xyxy": [12, 40, 50, 80]}],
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
            self.assertIn(b"amber box appears only when a barcode is decoded", page)
            self.assertIn(b"Save inspection report", page)
        with urlopen(self.base + "/inspection-report.js") as response:
            self.assertIn(b"buildInspectionReport", response.read())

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
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [12, 40, 50, 80])
        self.assertEqual(self.detector.last_image, b"fake jpeg bytes")

    def test_average_hash_is_stable_and_compact(self):
        from PIL import Image

        image = Image.new("RGB", (20, 10), color=(80, 120, 160))
        first = _average_hash(image)
        self.assertEqual(first, _average_hash(image.copy()))
        self.assertEqual(len(first), 16)

    def test_barcode_reader_receives_bgr_pixels(self):
        from unittest.mock import patch

        from PIL import Image

        class FakeBarcodeReader:
            def __init__(self):
                self.pixels = []

            def detectAndDecodeWithType(self, pixels):
                self.pixels.append(pixels[0, 0].tolist())
                return False, (), (), None

        reader = FakeBarcodeReader()
        with patch("cv2.barcode_BarcodeDetector", return_value=reader):
            _analyse_frame(Image.new("RGB", (20, 20), color=(255, 0, 0)))
        self.assertEqual(reader.pixels[0], [0, 0, 255])
        self.assertEqual(len(reader.pixels), 5)

    def test_upscaled_barcode_fallback_restores_original_coordinates(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image

        class FakeBarcodeReader:
            calls = 0

            def detectAndDecodeWithType(self, pixels):
                self.calls += 1
                if self.calls == 1:
                    return False, (), (), None
                self.fallback_shape = pixels.shape
                points = np.array([[[20, 10], [40, 10], [40, 30], [20, 30]]], dtype=float)
                return True, ("8888196176936",), ("EAN_13",), points

        reader = FakeBarcodeReader()
        with patch("cv2.barcode_BarcodeDetector", return_value=reader):
            result = _analyse_frame(Image.new("RGB", (50, 40), color=(255, 0, 0)))
        self.assertEqual(reader.fallback_shape, (80, 100))
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [10, 5, 20, 15])
        self.assertEqual(result["barcodes"][0]["value"], "8888196176936")

    def test_rotated_barcode_fallback_restores_original_coordinates(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image

        class FakeBarcodeReader:
            calls = 0

            def detectAndDecodeWithType(self, pixels):
                self.calls += 1
                if self.calls < 4:
                    return False, (), (), None
                points = np.array([[[10, 5], [20, 5], [20, 15], [10, 15]]], dtype=float)
                return True, ("8888196176936",), ("EAN_13",), points

        reader = FakeBarcodeReader()
        with patch("cv2.barcode_BarcodeDetector", return_value=reader):
            result = _analyse_frame(Image.new("RGB", (50, 40), color=(255, 0, 0)))
        self.assertEqual(reader.calls, 4)
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [5, 20, 15, 30])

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
