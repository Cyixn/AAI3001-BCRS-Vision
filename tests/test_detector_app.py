import json
import threading
import unittest
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bcrs_vision.detector_app import (
    UltralyticsDetector, _complete_tile_box, _container_tiles, _analyse_frame, _average_hash, _barcode_matched_detections, _decode_zxing,
    _deduplicate_container_boxes, _exclude_face_boxes, _needs_rotated_view,
    _barcode_detail, _prefer_face_free_container, _select_refinement_crop, make_handler,
)


class FakeDetector:
    model_name = "fake.pt"

    def predict(self, image_bytes, *, fast=False, bulk=False):
        self.last_image = image_bytes
        self.last_fast = fast
        self.last_bulk = bulk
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
    def test_batch_tiles_overlap_and_cover_entire_wide_frame(self):
        tiles = _container_tiles(1920, 1080)
        self.assertEqual(tiles, [(0, 0, 1080, 1080), (420, 0, 1500, 1080), (840, 0, 1920, 1080)])
        self.assertEqual(_container_tiles(640, 640), [])
        self.assertEqual(_container_tiles(1080, 1920)[-1], (0, 840, 1080, 1920))

    def test_partial_tile_fragment_cannot_count_as_a_second_container(self):
        tile = (420, 0, 1500, 1080)
        self.assertFalse(_complete_tile_box([0, 50, 220, 900], tile, 1920, 1080))
        self.assertFalse(_complete_tile_box([900, 50, 1080, 900], tile, 1920, 1080))
        self.assertTrue(_complete_tile_box([200, 0, 400, 1080], tile, 1920, 1080))

    def test_one_barcode_cannot_collapse_five_batch_containers_to_one(self):
        from unittest.mock import patch
        from io import BytesIO
        from PIL import Image
        # Keep the image square so this isolates association from tile merging.
        detector = UltralyticsDetector.__new__(UltralyticsDetector)
        detector._confidence = .1
        detector._display_confidence = .3
        detector._device = "cpu"
        detector._face_detector = None
        detector._lock = threading.Lock()
        boxes = [SimpleNamespace(
            conf=SimpleNamespace(item=lambda: .8), cls=SimpleNamespace(item=lambda: 0),
            xyxy=[SimpleNamespace(tolist=lambda i=i: [20+i*240, 20, 160+i*240, 900])],
        ) for i in range(5)]
        detector._model = SimpleNamespace(predict=lambda **kwargs: [
            SimpleNamespace(boxes=boxes, names={0: "plastic_bottle"})])
        payload = BytesIO()
        Image.new("RGB", (1280, 1280)).save(payload, format="PNG")
        analysis = {"barcodes": [{"value": "9336243003951", "bbox_xyxy": [40, 100, 100, 200]}],
                    "barcode_regions": [], "frame_quality": {"usable": True}}
        with patch("bcrs_vision.detector_app._analyse_frame", return_value=analysis), \
             patch("bcrs_vision.detector_app._detect_faces", return_value=[]):
            self.assertEqual(len(detector.predict(payload.getvalue())["detections"]), 1)
            self.assertEqual(len(detector.predict(payload.getvalue(), bulk=True)["detections"]), 5)

    def test_located_bars_without_a_valid_number_do_not_become_a_product_read(self):
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        polygon = np.float32([[60, 20], [90, 20], [90, 180], [60, 180]])
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=[]), \
             patch("bcrs_vision.detector_app._barcode_regions", return_value=[polygon]):
            result = _barcode_detail(Image.new("RGB", (300, 240)))
        self.assertEqual(result["barcodes"], [])
        self.assertEqual(result["barcode_regions"], [{"bbox_xyxy": [60, 20, 90, 180]}])

    def test_detail_crop_decoded_number_keeps_original_camera_coordinates(self):
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        polygon = np.float32([[100, 40], [180, 40], [180, 240], [100, 240]])
        read = {"value": "9336243003951", "type": "EAN_13", "bbox_xyxy": [2, 3, 80, 200]}
        with patch("bcrs_vision.detector_app._decode_zxing", side_effect=[[], [read]]), \
             patch("bcrs_vision.detector_app._barcode_regions", return_value=[polygon]):
            result = _barcode_detail(Image.new("RGB", (400, 300)))
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [100, 40, 180, 240])
        self.assertEqual(result["barcodes"][0]["value"], "9336243003951")

    def test_native_region_hint_reads_a_low_contrast_sideways_code(self):
        from unittest.mock import patch
        from PIL import Image
        import numpy as np
        import zxingcpp
        if not hasattr(zxingcpp, "create_barcode"):
            self.skipTest("ZXing writer is unavailable")
        code = zxingcpp.create_barcode("9336243003951", zxingcpp.BarcodeFormat.EAN13)
        pattern = Image.fromarray(np.asarray(zxingcpp.write_barcode_to_image(code, scale=2))).convert("L")
        faint = pattern.point(lambda pixel: round(135 + (pixel - 127) * .25))
        sideways = faint.transpose(Image.Transpose.ROTATE_90).convert("RGB")
        image = Image.new("RGB", (1920, 1080), (240, 240, 240))
        image.paste(sideways, (1100, 400))
        region = [1100, 400, 1100 + sideways.width, 400 + sideways.height]
        # The small-frame locator's hint must also work when the native-size
        # locator returns nothing; the actual ZXing decoder remains in use.
        with patch("bcrs_vision.detector_app._barcode_regions", return_value=[]):
            self.assertEqual(_decode_zxing(image), [])
            result = _barcode_detail(image, region)
        self.assertEqual(result["barcodes"][0]["value"], "9336243003951")
        self.assertEqual(result["barcodes"][0]["type"], "EAN_13")

    def test_weak_small_bottle_gets_tighter_second_view(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.28),
                              xyxy=[SimpleNamespace(tolist=lambda: [630, 45, 872, 746])])
        crop = _select_refinement_crop([box], [], 1340, 754)
        self.assertLess(crop[0], 630)
        self.assertGreater(crop[2], 872)
        self.assertLess(crop[2] - crop[0], 650)

    def test_face_contaminated_box_uses_bottle_side(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.22),
                              xyxy=[SimpleNamespace(tolist=lambda: [414, 95, 1292, 690])])
        crop = _select_refinement_crop([box], [[600, 250, 850, 650]], 1302, 730)
        self.assertGreater(crop[0], 700)
        self.assertEqual(crop[2], 1302)

    def test_separate_bottle_prevents_wide_face_box_from_being_displayed(self):
        face = [[515, 354, 762, 681]]
        wide = {"confidence": 0.28, "bbox_xyxy": [266, 261, 1019, 754]}
        bottle = {"confidence": 0.16, "bbox_xyxy": [1061, 0, 1340, 754]}
        self.assertEqual(_prefer_face_free_container([wide, bottle], face, []), [bottle])
        self.assertEqual(_prefer_face_free_container([wide], face, []), [wide])

    def test_strong_box_does_not_trigger_another_model_pass(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.85),
                              xyxy=[SimpleNamespace(tolist=lambda: [20, 50, 1200, 550])])
        self.assertIsNone(_select_refinement_crop([box], [], 1302, 730))

    def test_face_rejected_upright_guess_still_triggers_sideways_search(self):
        face_box = {"bbox_xyxy": [308, 175, 849, 720]}
        face = [[536, 407, 806, 749]]
        self.assertTrue(_needs_rotated_view([face_box], face, []))
        self.assertFalse(_needs_rotated_view(
            [{"bbox_xyxy": [200, 150, 350, 650]}], face, [],
        ))

    def test_two_classes_on_same_container_keep_only_stronger_box(self):
        can = {"confidence": 0.23, "bbox_xyxy": [849, 126, 1142, 807]}
        bottle = {"confidence": 0.16, "bbox_xyxy": [845, 118, 1143, 803]}
        separate = {"confidence": 0.35, "bbox_xyxy": [20, 20, 120, 350]}
        self.assertEqual(_deduplicate_container_boxes([bottle, separate, can]), [separate, can])

    def test_partly_offset_boxes_on_one_container_are_collapsed(self):
        left = {"confidence": 0.19, "bbox_xyxy": [560, 150, 900, 870]}
        right = {"confidence": 0.13, "bbox_xyxy": [650, 160, 880, 860]}
        self.assertEqual(_deduplicate_container_boxes([right, left]), [left])

    def test_rotated_tighter_box_wins_over_oversized_face_overlap(self):
        loose = {"confidence": 0.148, "bbox_xyxy": [375, 90, 1187, 651]}
        tight = {"confidence": 0.142, "bbox_xyxy": [361, 255, 1218, 469]}
        self.assertEqual(
            _deduplicate_container_boxes([loose, tight], threshold=0.3, prefer_compact=True),
            [tight],
        )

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

    def test_head_and_torso_false_box_is_removed_even_when_face_is_small_fraction(self):
        person_shaped_box = {"confidence": 0.50, "bbox_xyxy": [0, 0, 400, 700]}
        actual_bottle = {"confidence": 0.48, "bbox_xyxy": [430, 80, 540, 620]}
        face_box = [[125, 70, 265, 230]]
        self.assertEqual(
            _exclude_face_boxes([person_shaped_box, actual_bottle], face_box, []),
            [actual_bottle],
        )

    def test_horizontal_bottle_held_across_face_is_not_removed(self):
        bottle = {"confidence": 0.15, "bbox_xyxy": [375, 255, 1187, 469]}
        face = [[547, 337, 805, 696]]
        self.assertEqual(_exclude_face_boxes([bottle], face, []), [bottle])

    def test_thin_partial_face_guess_is_removed_even_without_face_center_inside(self):
        guess = {"confidence": 0.2, "bbox_xyxy": [518, 67, 660, 552]}
        face = [[553, 173, 816, 529]]
        self.assertEqual(_exclude_face_boxes([guess], face, []), [])

    def test_face_only_proposal_does_not_trigger_face_side_crop(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.2),
                              xyxy=[SimpleNamespace(tolist=lambda: [462, 50, 849, 674])])
        self.assertIsNone(_select_refinement_crop([box], [[553, 173, 816, 529]], 1340, 754))

    def test_diagonal_face_and_bottle_box_is_not_accepted_as_tight_horizontal_bottle(self):
        guess = {"confidence": 0.24, "bbox_xyxy": [390, 70, 1295, 655]}
        face = [[552, 155, 825, 525]]
        self.assertEqual(_exclude_face_boxes([guess], face, []), [])

    def test_wide_face_prediction_is_removed_without_bottle(self):
        false_box = {"confidence": 0.35, "bbox_xyxy": [371, 302, 909, 720]}
        face = [[446, 402, 684, 711]]
        self.assertEqual(_exclude_face_boxes([false_box], face, []), [])

    def test_partial_face_overlap_does_not_hide_real_bottle(self):
        bottle = {"confidence": 0.62, "bbox_xyxy": [220, 70, 350, 620]}
        face_box = [[125, 70, 265, 230]]
        self.assertEqual(_exclude_face_boxes([bottle], face_box, []), [bottle])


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
            self.assertIn(b"Scan results", page)
            self.assertIn(b"Product volume: 150 ml to 3 L", page)
            self.assertIn(b"Capture high-resolution still", page)
            self.assertIn(b"solid blue means a barcode was decoded", page)
            self.assertNotIn(b"human-assisted", page)
            self.assertNotIn(b'id="human-review"', page)
            self.assertIn(b"BCRS mark</strong>", page)
            self.assertIn(b"Save inspection report", page)
        with urlopen(self.base + "/inspection-report.js") as response:
            self.assertIn(b"buildInspectionReport", response.read())
        with urlopen(self.base + "/live-boxes.js") as response:
            self.assertIn(b"smoothLiveBox", response.read())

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

    def test_detail_barcode_scan_does_not_run_container_model(self):
        from io import BytesIO
        from unittest.mock import patch
        from PIL import Image

        payload = BytesIO()
        Image.new("RGB", (80, 40), "white").save(payload, format="JPEG")
        barcode = {"value": "9551234567890", "type": "EAN_13", "bbox_xyxy": [5, 5, 35, 30]}
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=[barcode]):
            request = Request(self.base + "/api/barcode", data=payload.getvalue(),
                              headers={"Content-Type": "image/jpeg"}, method="POST")
            with urlopen(request) as response:
                result = json.load(response)
        self.assertEqual((result["width"], result["height"]), (80, 40))
        self.assertEqual(result["barcodes"], [barcode])
        self.assertEqual(result["product_matches"][0]["volume_ml"], 320)
        self.assertFalse(hasattr(self.detector, "last_image"))

    def test_detail_region_is_normalised_and_invalid_regions_are_rejected(self):
        from io import BytesIO
        from unittest.mock import patch
        from PIL import Image
        payload = BytesIO()
        Image.new("RGB", (100, 200), "white").save(payload, format="PNG")
        with patch("bcrs_vision.detector_app._barcode_detail", return_value={"barcodes": []}) as reader:
            request = Request(self.base + "/api/barcode?region=0.2,0.3,0.5,0.8", data=payload.getvalue(),
                              headers={"Content-Type": "image/png"})
            with urlopen(request):
                pass
            self.assertEqual(reader.call_args.args[1], [20, 60, 50, 160])
        for region in ("nan,0,1,1", "0,0,1", "0.8,0,0.2,1", "0,0,2,1"):
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(self.base + "/api/barcode?region=" + region, data=payload.getvalue(),
                                headers={"Content-Type": "image/png"}))
            self.assertEqual(error.exception.code, 400)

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

    def test_batch_request_selects_multiple_container_path(self):
        request = Request(self.base + "/api/detect?mode=live&batch=1", data=b"fake jpeg bytes",
                          headers={"Content-Type": "image/jpeg"}, method="POST")
        with urlopen(request) as response:
            result = json.load(response)
        self.assertTrue(self.detector.last_bulk)
        self.assertEqual(len(result["detections"]), 1)

    def test_experimental_mark_boxes_are_opt_in_and_do_not_change_checklist_data(self):
        class FakeMarkPreview:
            def __init__(self):
                self.calls = 0

            def predict(self, image_bytes):
                self.calls += 1
                self.image = image_bytes
                return {"marks": [{"bbox_xyxy": [15, 30, 35, 50], "confidence": 0.82}]}

        preview = FakeMarkPreview()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, max_upload_bytes=1024,
                                           mark_preview=preview)
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/health") as response:
                self.assertTrue(json.load(response)["experimental_mark_available"])
            for suffix in ("", "?mode=live&mark_test=1"):
                request = Request(base + "/api/detect" + suffix, data=b"fake jpeg bytes",
                                  headers={"Content-Type": "image/jpeg"}, method="POST")
                with urlopen(request) as response:
                    result = json.load(response)
                self.assertEqual(result["detections"][0]["class_name"], "metal_can")
                self.assertEqual("mark_candidates" in result, bool(suffix))
            self.assertTrue(self.detector.last_fast)
            self.assertEqual(preview.calls, 1)
            self.assertEqual(preview.image, b"fake jpeg bytes")
            self.assertEqual(result["mark_candidates"][0]["confidence"], 0.82)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_mark_request_requires_loaded_preview(self):
        request = Request(self.base + "/api/detect?mark_test=1", data=b"fake jpeg bytes",
                          headers={"Content-Type": "image/jpeg"}, method="POST")
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 400)

    def test_experimental_mark_failure_keeps_container_result(self):
        class FailingMarkPreview:
            def predict(self, _image_bytes):
                raise RuntimeError("model problem")

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, mark_preview=FailingMarkPreview())
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/api/detect?mark_test=1",
                              data=b"fake jpeg bytes", headers={"Content-Type": "image/jpeg"},
                              method="POST")
            with urlopen(request) as response:
                result = json.load(response)
            self.assertEqual(result["detections"][0]["class_name"], "metal_can")
            self.assertEqual(result["mark_candidates"], [])
            self.assertEqual(result["mark_error"], "Experimental mark inference failed")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_mark_preview_endpoint_does_not_run_container_detector(self):
        class FakeMarkPreview:
            def predict(self, image_bytes):
                return {"width": 100, "height": 200, "marks": [
                    {"bbox_xyxy": [15, 30, 35, 50], "confidence": 0.82}
                ]}

        class CountingDetector(FakeDetector):
            calls = 0

            def predict(self, image_bytes, *, fast=False, bulk=False):
                self.calls += 1
                return super().predict(image_bytes, fast=fast)

        detector = CountingDetector()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(detector, mark_preview=FakeMarkPreview())
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/api/mark-preview",
                              data=b"fake jpeg bytes", headers={"Content-Type": "image/jpeg"},
                              method="POST")
            with urlopen(request) as response:
                result = json.load(response)
            self.assertEqual(result["marks"][0]["confidence"], 0.82)
            self.assertEqual(detector.calls, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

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
