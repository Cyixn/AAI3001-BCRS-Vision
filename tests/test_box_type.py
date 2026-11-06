from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from bcrs_vision.box_type import BoxType, box_crop, recheck_classes
from bcrs_vision.closeup_type import CLASSES, closeup_model


def det(name, confidence, box):
    return {"class_id": 0 if name == "plastic_bottle" else 1, "class_name": name,
            "confidence": confidence, "bbox_xyxy": box}


class BoxCropTest(unittest.TestCase):
    def test_crop_keeps_the_box_shape_by_padding_not_stretching(self):
        image = Image.new("RGB", (400, 400), (0, 0, 0))
        image.paste((255, 0, 0), (100, 50, 140, 250))  # a slim 40 x 200 red item
        crop = box_crop(image, [100, 50, 140, 250], pad=0.0)
        self.assertEqual(crop.size, (224, 224))
        # Centre column is the item; the far left and right are padding, not stretched item.
        self.assertEqual(crop.getpixel((112, 112)), (255, 0, 0))
        self.assertNotEqual(crop.getpixel((5, 112)), (255, 0, 0))
        self.assertNotEqual(crop.getpixel((218, 112)), (255, 0, 0))

    def test_crop_is_clamped_to_the_image(self):
        image = Image.new("RGB", (100, 100), (0, 255, 0))
        self.assertEqual(box_crop(image, [-20, -20, 50, 120], pad=0.1).size, (224, 224))


class RecheckClassesTest(unittest.TestCase):
    def test_confident_check_replaces_the_detector_class(self):
        out = recheck_classes([det("plastic_bottle", 0.8, [0, 0, 10, 30])],
                              [{"plastic_bottle": 0.1, "metal_can": 0.85, "other": 0.05}], threshold=0.6)
        self.assertEqual((out[0]["class_name"], out[0]["class_id"]), ("metal_can", 1))
        self.assertEqual(out[0]["detector_class_name"], "plastic_bottle")

    def test_unsure_check_keeps_the_detector_class(self):
        out = recheck_classes([det("plastic_bottle", 0.8, [0, 0, 10, 30])],
                              [{"plastic_bottle": 0.4, "metal_can": 0.5, "other": 0.1}], threshold=0.6)
        self.assertEqual(out[0]["class_name"], "plastic_bottle")

    def test_box_the_check_calls_other_is_dropped(self):
        # Empty-frame false boxes (chair, head) score high "other"; real items almost never do.
        boxes = [det("metal_can", 0.8, [0, 0, 10, 30]), det("metal_can", 0.7, [50, 0, 60, 30])]
        out = recheck_classes(boxes, [{"plastic_bottle": 0.0, "metal_can": 0.05, "other": 0.95},
                                      {"plastic_bottle": 0.3, "metal_can": 0.2, "other": 0.5}], threshold=0.6)
        self.assertEqual([d["bbox_xyxy"] for d in out], [[50, 0, 60, 30]])

    def test_two_boxes_on_one_item_merge_once_they_share_a_class(self):
        # NMS runs per class, so one item can hold a bottle box and a can box.
        boxes = [det("metal_can", 0.7, [0, 0, 10, 30]), det("plastic_bottle", 0.6, [0, 0, 10, 29]),
                 det("metal_can", 0.5, [50, 0, 60, 30])]
        can = {"plastic_bottle": 0.05, "metal_can": 0.9, "other": 0.05}
        out = recheck_classes(boxes, [can, can, can], threshold=0.6)
        self.assertEqual([(d["class_name"], d["confidence"]) for d in out],
                         [("metal_can", 0.7), ("metal_can", 0.5)])

    def test_neighbouring_items_are_not_merged(self):
        boxes = [det("metal_can", 0.7, [0, 0, 10, 30]), det("metal_can", 0.6, [6, 0, 16, 30])]  # IoU 0.25
        can = {"plastic_bottle": 0.05, "metal_can": 0.9, "other": 0.05}
        self.assertEqual(len(recheck_classes(boxes, [can, can], threshold=0.6)), 2)


class BoxTypeTest(unittest.TestCase):
    def save(self, folder, kind="box_type", **extra):
        path = Path(folder) / "best.pt"
        torch.save({"kind": kind, "classes": list(CLASSES), "backbone": "mobilenet_v3_large",
                    "state_dict": closeup_model("mobilenet_v3_large").state_dict(), "temperature": 2.0,
                    **extra}, path)
        return path

    def test_caller_threshold_is_used_even_if_the_checkpoint_stores_one(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(BoxType(self.save(folder, threshold=0.9), threshold=0.7).threshold, 0.7)

    def test_check_runs_on_the_device_the_model_is_on(self):
        with tempfile.TemporaryDirectory() as folder:
            checker = BoxType(self.save(folder))
        if torch.cuda.is_available():
            checker.model.to("cuda")
        self.assertEqual(len(checker.check(Image.new("RGB", (64, 64)), [[0, 0, 32, 64]])), 1)

    def test_checks_every_box_in_one_call(self):
        with tempfile.TemporaryDirectory() as folder:
            checker = BoxType(self.save(folder))
            image = Image.new("RGB", (200, 100), (30, 60, 90))
            probs = checker.check(image, [[0, 0, 50, 100], [100, 10, 140, 90], [150, 0, 200, 50]])
        self.assertEqual(len(probs), 3)
        for p in probs:
            self.assertEqual(set(p), set(CLASSES))
            self.assertAlmostEqual(sum(p.values()), 1.0, places=5)
        self.assertEqual(checker.check(image, []), [])

    def test_rejects_a_close_up_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                BoxType(self.save(folder, kind="closeup_type"))


if __name__ == "__main__":
    unittest.main()
