import io
from pathlib import Path
import tempfile
import threading
import unittest

from PIL import Image
import torch

from bcrs_vision.closeup_type import (CloseupType, centre_box, centre_crop, clip_result, closeup_transform, fit_temperature,
                                      parse_clip_name, rolling_mean)


class CloseupTypeTests(unittest.TestCase):
    def model(self, logits, temperature=1.0):
        model = CloseupType.__new__(CloseupType)
        model.transform = closeup_transform()
        model.model = lambda tensor: torch.tensor([logits] * len(tensor), dtype=torch.float32)
        model.lock = threading.Lock()
        model.model_name = "test-closeup"
        model.threshold = .8
        model.temperature = temperature
        model.centre_fraction = .7
        return model

    def image(self, size=(400, 250)):
        data = io.BytesIO()
        Image.new("RGB", size, "gray").save(data, format="PNG")
        return data.getvalue()

    def test_centre_crop_landscape_and_portrait(self):
        for box, expected in ((centre_box(400, 250, .7), (112.5, 37.5, 287.5, 212.5)),
                              (centre_box(250, 400, .7), (37.5, 112.5, 212.5, 287.5))):
            for value, want in zip(box, expected):
                self.assertAlmostEqual(value, want, delta=1)
        self.assertEqual(centre_crop(Image.new("RGB", (400, 250))).size, (224, 224))
        self.assertEqual(centre_crop(Image.new("RGB", (250, 400))).size, (224, 224))

    def test_probabilities_are_temperature_softmax(self):
        result = self.model([2, 0, 0], temperature=2).predict(self.image())
        self.assertAlmostEqual(result["probabilities"]["plastic_bottle"], .5761, places=4)

    def test_confident_can_is_labelled(self):
        result = self.model([0, 6, 0]).predict(self.image())
        self.assertEqual(result["label"], "metal_can")
        self.assertGreater(result["confidence"], .99)
        self.assertTrue(result["experimental"])

    def test_other_never_becomes_label(self):
        self.assertEqual(self.model([0, 0, 9]).predict(self.image())["label"], "unclear")

    def test_below_threshold_is_unclear(self):
        self.assertEqual(self.model([1, .9, -5]).predict(self.image())["label"], "unclear")

    def test_unreadable_image_rejected(self):
        with self.assertRaises(ValueError):
            self.model([0, 0, 0]).predict(b"not an image")

    def test_fit_temperature_prefers_softer_for_overconfident(self):
        logits = torch.tensor([[6., 0, 0], [0, 6., 0], [6., 0, 0], [0, 0, 6.]])
        targets = torch.tensor([0, 0, 1, 2])  # half the confident answers are wrong
        self.assertGreater(fit_temperature(logits, targets), 1)

    def test_wrong_checkpoint_kind_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save({"kind": "condition", "classes": ["intact", "crushed"]}, path)
            with self.assertRaises(ValueError):
                CloseupType(path)



def can(p):
    return {"plastic_bottle": (1 - p) / 2, "metal_can": p, "other": (1 - p) / 2}


def bottle(p):
    return {"plastic_bottle": p, "metal_can": (1 - p) / 2, "other": (1 - p) / 2}


class ClipEvaluationTests(unittest.TestCase):
    def test_parse_clip_name_valid_and_invalid(self):
        self.assertEqual(parse_clip_name(Path("metal_can__coke.mp4")), ("metal_can", "coke"))
        self.assertEqual(parse_clip_name(Path("plastic_bottle__green_tea_500.webm")), ("plastic_bottle", "green_tea_500"))
        self.assertEqual(parse_clip_name(Path("other__face.mp4")), ("other", "face"))
        for bad in ("can__coke.mp4", "metal_can-coke.mp4", "background__x.mp4"):
            with self.assertRaises(ValueError):
                parse_clip_name(Path(bad))

    def test_clip_passes_when_correct_reaches_threshold_by_5s(self):
        timeline = [(t / 7, can(.6 if t < 14 else .95)) for t in range(70)]
        result = clip_result(timeline, "metal_can")
        self.assertTrue(result["passed"])
        self.assertLess(result["time_to_correct_s"], 5)

    def test_clip_fails_if_wrong_class_ever_reaches_threshold(self):
        timeline = [(t / 7, can(.95) if t < 50 else bottle(.95)) for t in range(70)]
        result = clip_result(timeline, "metal_can")
        self.assertTrue(result["wrong_reached"])
        self.assertFalse(result["passed"])

    def test_clip_fails_if_correct_after_deadline(self):
        timeline = [(t / 7, can(.5 if t / 7 < 5.5 else .99)) for t in range(70)]
        result = clip_result(timeline, "metal_can")
        self.assertGreater(result["time_to_correct_s"], 5)
        self.assertFalse(result["passed"])

    def test_other_clip_passes_only_if_no_type_is_ever_shown(self):
        other = {"plastic_bottle": .1, "metal_can": .1, "other": .8}
        self.assertTrue(clip_result([(t / 7, other) for t in range(70)], "other")["passed"])
        timeline = [(t / 7, other if t < 40 else can(.9)) for t in range(70)]
        result = clip_result(timeline, "other")
        self.assertTrue(result["wrong_reached"])
        self.assertFalse(result["passed"])

    def test_python_and_js_rolling_agree(self):
        # Same fixture as tests/test_closeup_rolling.js "shared fixture mean matches the Python helper".
        samples = [(0, can(.9)), (.5, can(.8)), (1.0, can(.7)), (3.0, can(.95)), (3.5, can(.85))]
        self.assertAlmostEqual(rolling_mean(samples, 3.5)["metal_can"], .9)


if __name__ == "__main__":
    unittest.main()
