"""The experimental preview serves boxes without changing the scanner API."""

import json
import io
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

from PIL import Image
from bcrs_vision.mark_preview import MarkPreview, make_handler, unrotate_box


class FakePreview:
    name = "mark-test.pt"
    confidence = 0.25

    def predict(self, content):
        if content != b"image bytes":
            raise ValueError("unexpected image")
        return {"width": 100, "height": 80, "inference_ms": 1.0,
                "marks": [{"bbox_xyxy": [10, 20, 30, 40], "confidence": 0.8}]}


class MarkPreviewTests(unittest.TestCase):
    def test_weak_mark_does_not_block_stronger_rotation_retry(self):
        def box(coords,confidence):
            return SimpleNamespace(xyxy=[SimpleNamespace(tolist=lambda:coords)],conf=SimpleNamespace(item=lambda:confidence))
        model=Mock();model.predict.side_effect=[
            [SimpleNamespace(boxes=[box([20,10,40,30],.61)])],
            [SimpleNamespace(boxes=[box([10,60,30,80],.88)])],
            [SimpleNamespace(boxes=[])]]
        content=io.BytesIO();Image.new('RGB',(100,80)).save(content,format='PNG')
        with TemporaryDirectory() as directory,patch('ultralytics.YOLO',return_value=model):
            weights=Path(directory)/'mark.pt';weights.touch()
            result=MarkPreview(weights,rotated_fallback=True).predict(content.getvalue())
        self.assertEqual(len(result['marks']),1)
        self.assertEqual(result['marks'][0]['confidence'],.88)
        self.assertEqual(result['marks'][0]['bbox_xyxy'],[20,10,40,30])

    def test_selected_device_is_used_for_original_and_rotated_mark_inference(self):
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=[])]
        content = io.BytesIO()
        Image.new("RGB", (100, 80)).save(content, format="JPEG")
        with TemporaryDirectory() as directory, patch("ultralytics.YOLO", return_value=model):
            weights = Path(directory) / "mark.pt"
            weights.touch()
            preview = MarkPreview(weights, rotated_fallback=True, device="mps")
            preview.predict(content.getvalue())
        self.assertEqual(model.predict.call_count, 3)
        self.assertEqual([call.kwargs["device"] for call in model.predict.call_args_list], ["mps"] * 3)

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
