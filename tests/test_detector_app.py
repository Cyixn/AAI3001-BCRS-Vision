import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bcrs_vision.detector_app import (
    _analyse_frame, _average_hash, _barcode_matched_detections, _decode_zxing,
    _exclude_face_boxes, make_handler,
)


class FakeDetector:
    model_name = "fake.pt"

    def predict(self, image_bytes, *, fast=False):
        self.last_image = image_bytes
        self.last_fast = fast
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


class BarcodeAssociationTests(unittest.TestCase):
    def test_unique_barcode_keeps_its_container_and_omits_face_candidate(self):
        bottle = {"confidence": 0.69, "bbox_xyxy": [10, 0, 80, 190]}
        face = {"confidence": 0.40, "bbox_xyxy": [110, 30, 170, 190]}
        barcode = {"value": "8881961176936", "bbox_xyxy": [40, 70, 60, 140]}
        self.assertEqual(_barcode_matched_detections([bottle, face], [barcode]), [bottle])

    def test_ambiguous_or_unlocalized_barcode_keeps_raw_candidates(self):
        detections = [{"confidence": 0.69, "bbox_xyxy": [10, 0, 80, 190]},
                      {"confidence": 0.40, "bbox_xyxy": [110, 30, 170, 190]}]
        one = {"value": "123", "bbox_xyxy": [40, 70, 60, 140]}
        other = {"value": "456", "bbox_xyxy": [45, 80, 55, 100]}
        self.assertEqual(_barcode_matched_detections(detections, [one, other]), detections)
        self.assertEqual(_barcode_matched_detections(detections, []), detections)
        self.assertEqual(_barcode_matched_detections(detections, [{"value": "123"}]), detections)

    def test_face_only_candidate_is_removed_without_barcode(self):
        face_candidate = {"confidence": 0.50, "bbox_xyxy": [20, 10, 120, 190]}
        self.assertEqual(
            _exclude_face_boxes([face_candidate], [[32, 35, 108, 145]], []), []
        )

    def test_bottle_beside_face_and_barcode_matched_bottle_remain(self):
        bottle = {"confidence": 0.65, "bbox_xyxy": [0, 20, 70, 190]}
        face = {"confidence": 0.50, "bbox_xyxy": [100, 10, 190, 190]}
        face_box = [[113, 36, 178, 145]]
        self.assertEqual(_exclude_face_boxes([bottle, face], face_box, []), [bottle])
        barcode = {"value": "123", "bbox_xyxy": [120, 80, 145, 120]}
        self.assertEqual(_exclude_face_boxes([face], face_box, [barcode]), [face])


class DetectorAppTests(unittest.TestCase):
    def setUp(self):
        self.detector = FakeDetector()
        self.catalog = {"9551234567890": {
            "barcode": "9551234567890", "name": "Test can", "volume_ml": 320,
            "container_class": "metal_can", "verification": "photo_checked",
            "evidence_images": ["test-image.jpg"],
        }}
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, max_upload_bytes=1024, product_catalog=self.catalog)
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
            health = json.load(response)
            self.assertEqual(health["model"], "fake.pt")
            self.assertEqual(health["catalog_products"], 1)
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
        self.assertEqual(result["product_matches"][0]["volume_ml"], 320)
        self.assertFalse(result["product_matches"][0]["registry_verified"])
        self.assertEqual(self.detector.last_image, b"fake jpeg bytes")
        self.assertFalse(self.detector.last_fast)

    def test_live_request_selects_fast_scan(self):
        request = Request(
            self.base + "/api/detect?mode=live",
            data=b"fake jpeg bytes",
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urlopen(request) as response:
            self.assertEqual(json.load(response)["detections"][0]["class_name"], "metal_can")
        self.assertTrue(self.detector.last_fast)

    def test_average_hash_is_stable_and_compact(self):
        from PIL import Image

        image = Image.new("RGB", (20, 10), color=(80, 120, 160))
        first = _average_hash(image)
        self.assertEqual(first, _average_hash(image.copy()))
        self.assertEqual(len(first), 16)

    def test_zxing_reader_returns_decoded_value_and_image_box(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from PIL import Image

        point = lambda x, y: SimpleNamespace(x=x, y=y)
        position = SimpleNamespace(
            top_left=point(30, 80), top_right=point(30, 20),
            bottom_right=point(10, 20), bottom_left=point(10, 80),
        )
        item = SimpleNamespace(format="EAN-13", valid=True, text="8885022760130", position=position)
        with patch("zxingcpp.read_barcodes", return_value=[item]):
            result = _decode_zxing(Image.new("RGB", (100, 100)))
        self.assertEqual(result, [{
            "value": "8885022760130", "type": "EAN_13",
            "bbox_xyxy": [10, 20, 30, 80],
        }])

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

    def test_opencv_box_replaces_matching_zxing_scan_strip(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image

        class FakeBarcodeReader:
            def detectAndDecodeWithType(self, pixels):
                points = np.array([[[10, 20], [70, 20], [70, 80], [10, 80]]], dtype=float)
                return True, ("8885022760130",), ("EAN_13",), points

        zxing = [{"value": "8885022760130", "type": "EAN_13", "bbox_xyxy": [30, 20, 35, 80]}]
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=zxing), \
             patch("cv2.barcode_BarcodeDetector", return_value=FakeBarcodeReader()):
            result = _analyse_frame(Image.new("RGB", (100, 100)), fast=True)
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [10, 20, 70, 80])

    def test_live_scan_skips_expensive_barcode_fallback(self):
        from unittest.mock import patch

        from PIL import Image

        class FakeBarcodeReader:
            calls = 0

            def detectAndDecodeWithType(self, pixels):
                self.calls += 1
                return False, (), (), None

        reader = FakeBarcodeReader()
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=[]), \
             patch("cv2.barcode_BarcodeDetector", return_value=reader):
            _analyse_frame(Image.new("RGB", (100, 100)), fast=True)
        self.assertEqual(reader.calls, 1)

    def test_zxing_only_scan_strip_gets_approximate_barcode_box(self):
        from unittest.mock import patch

        from PIL import Image

        class FakeBarcodeReader:
            def detectAndDecodeWithType(self, pixels):
                return False, (), (), None

        zxing = [{"value": "6979871880520", "type": "EAN_13", "bbox_xyxy": [45, 25, 50, 65]}]
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=zxing), \
             patch("cv2.barcode_BarcodeDetector", return_value=FakeBarcodeReader()):
            result = _analyse_frame(Image.new("RGB", (100, 100)), fast=True)
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [33, 21, 62, 69])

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
