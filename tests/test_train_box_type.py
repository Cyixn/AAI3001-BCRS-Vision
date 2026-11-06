from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_box_type import Crop, is_slim_can, jitter_box, label_detector_boxes, read_crops, sample_weights  # noqa: E402


def crop(label, w, h):
    return Crop(image=None, box=(0, 0, w, h), label=label, source="x")


class SlimCanTest(unittest.TestCase):
    def test_slim_means_a_long_narrow_can_in_any_orientation(self):
        self.assertTrue(is_slim_can(crop("metal_can", 40, 110)))
        self.assertTrue(is_slim_can(crop("metal_can", 110, 40)))   # lying down
        self.assertFalse(is_slim_can(crop("metal_can", 60, 110)))  # a regular 330 ml can
        self.assertFalse(is_slim_can(crop("plastic_bottle", 40, 110)))


class SampleWeightTest(unittest.TestCase):
    def test_classes_get_equal_total_weight_and_slim_cans_count_extra(self):
        crops = [crop("plastic_bottle", 40, 110)] * 6 + [crop("metal_can", 60, 110)] * 3 + \
                [crop("metal_can", 40, 110)] + [crop("other", 50, 50)] * 2
        weights = sample_weights(crops, slim_boost=3.0)
        by_class = {}
        for c, w in zip(crops, weights):
            by_class[c.label] = by_class.get(c.label, 0) + w
        for total in by_class.values():
            self.assertAlmostEqual(total, 1 / 3)
        self.assertAlmostEqual(weights[9] / weights[6], 3.0)  # the slim can vs a regular can


class JitterTest(unittest.TestCase):
    def test_jittered_box_stays_inside_the_image_and_near_the_item(self):
        rng = random.Random(0)
        for _ in range(200):
            x1, y1, x2, y2 = jitter_box((100, 100, 140, 210), 300, 300, rng)
            self.assertTrue(0 <= x1 < x2 <= 300 and 0 <= y1 < y2 <= 300)
            # Still mostly the same item: centre within a quarter of the box size.
            self.assertLess(abs((x1 + x2) / 2 - 120), 0.25 * 40 + 1)
            self.assertLess(abs((y1 + y2) / 2 - 155), 0.25 * 110 + 1)


class ReadCropsTest(unittest.TestCase):
    def test_keep_selects_photos_by_name_so_layouts_can_be_split(self):
        import tempfile
        from PIL import Image

        root = Path(tempfile.mkdtemp())
        for kind in ("images", "labels"):
            (root / kind / "train").mkdir(parents=True)
        for stem in ("S1-A-1", "S5-A-1"):
            Image.new("RGB", (100, 100)).save(root / "images/train" / f"{stem}.jpg")
            (root / "labels/train" / f"{stem}.txt").write_text("1 0.5 0.5 0.2 0.4\n")
        crops = read_crops(root, "train", "real", random.Random(0), keep=lambda stem: not stem.startswith("S5"))
        self.assertEqual([(c.label, c.source) for c in crops], [("metal_can", "real/train/S1-A-1")])

    def test_with_a_detector_crops_come_from_its_boxes_labelled_against_the_items(self):
        import tempfile
        from PIL import Image

        root = Path(tempfile.mkdtemp())
        for kind in ("images", "labels"):
            (root / kind / "train").mkdir(parents=True)
        Image.new("RGB", (100, 100)).save(root / "images/train/p.jpg")
        (root / "labels/train/p.txt").write_text("1 0.5 0.5 0.2 0.4\n")  # can at (40, 30, 60, 70)
        found = [(41, 31, 60, 70), (0, 80, 20, 100), (40, 30, 60, 45)]  # on the can, background, half
        crops = read_crops(root, "train", "det", random.Random(0), detector=lambda image: found)
        self.assertEqual([c.label for c in crops], ["metal_can", "other"])
        self.assertEqual(crops[0].image.size[0] > 0, True)


class LabelDetectorBoxesTest(unittest.TestCase):
    TRUTHS = [("plastic_bottle", (0, 0, 100, 200)), ("metal_can", (300, 0, 360, 100))]

    def test_a_box_on_an_item_takes_that_items_class_whatever_the_detector_said(self):
        self.assertEqual(label_detector_boxes(self.TRUTHS, [(5, 5, 100, 190), (300, 5, 360, 100)]),
                         ["plastic_bottle", "metal_can"])

    def test_a_box_on_background_is_other(self):
        self.assertEqual(label_detector_boxes(self.TRUTHS, [(150, 300, 250, 400)]), ["other"])

    def test_a_box_half_on_an_item_is_skipped(self):
        # IoU with the bottle is 0.4: neither a clean item crop nor clear background.
        self.assertEqual(label_detector_boxes(self.TRUTHS, [(0, 0, 100, 80)]), [None])

    def test_photos_without_items_make_every_box_other(self):
        self.assertEqual(label_detector_boxes([], [(0, 0, 10, 10)]), ["other"])


if __name__ == "__main__":
    unittest.main()
