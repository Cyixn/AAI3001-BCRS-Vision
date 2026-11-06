from pathlib import Path
import tempfile
import unittest

from PIL import Image

from bcrs_vision.grounding_labels import class_from_phrase, crop_around, kaggle_records, upright


class PhraseTest(unittest.TestCase):
    def test_phrase_maps_classes(self):
        self.assertEqual(class_from_phrase("aluminium can"), "metal_can")
        self.assertEqual(class_from_phrase("can"), "metal_can")
        self.assertEqual(class_from_phrase("plastic bottle"), "plastic_bottle")
        self.assertIsNone(class_from_phrase("aluminium can plastic bottle"))
        self.assertIsNone(class_from_phrase(""))

    def test_partial_phrases_map_classes(self):
        self.assertEqual(class_from_phrase("aluminium"), "metal_can")
        self.assertEqual(class_from_phrase("plastic"), "plastic_bottle")
        self.assertIsNone(class_from_phrase("aluminium plastic bottle"))


class UprightTest(unittest.TestCase):
    def test_upright_applies_exif(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rotated.jpg"
            exif = Image.Exif()
            exif[0x0112] = 6  # rotate 90 degrees on display
            Image.new("RGB", (40, 20)).save(path, exif=exif)
            image = upright(path)
            self.assertEqual(image.size, (20, 40))
            self.assertEqual(image.mode, "RGB")


def box(xyxy, phrase, score=0.6):
    return {"bbox_xyxy": xyxy, "phrase": phrase, "class_name": class_from_phrase(phrase), "score": score}


class KaggleTest(unittest.TestCase):
    root = Path("C:/data")

    def manifest(self, rows):
        return {"records": [{"path": str(self.root / "external" / folder / name), "label": label, "sha256": sha}
                            for folder, name, label, sha in rows]}

    def detections(self, items):
        return {f"external/{key}": {"width": 100, "height": 200, "boxes": boxes} for key, boxes in items.items()}

    def test_kaggle_keeps_single_agreeing_box(self):
        manifest = self.manifest([("AluCan", "a.jpg", "metal_can", "h1"), ("AluCan", "b.jpg", "metal_can", "h2"),
                                  ("AluCan", "c.jpg", "metal_can", "h3"), ("PET", "d.jpg", "plastic_bottle", "h4"),
                                  ("AluCan", "e.jpg", "metal_can", "dup")])
        detections = self.detections({
            "AluCan/a.jpg": [box([10, 10, 50, 90], "aluminium can")],
            "AluCan/b.jpg": [],
            "AluCan/c.jpg": [box([0, 0, 20, 20], "can"), box([60, 60, 90, 190], "can")],
            "PET/d.jpg": [box([10, 10, 50, 90], "can")],
            "AluCan/e.jpg": [box([10, 10, 50, 90], "can")]})
        records, counts = kaggle_records(manifest, detections, {"dup"}, self.root)
        self.assertEqual([r["image_id"] for r in records], ["KAGGLE-AluCan-a"])
        record = records[0]
        self.assertEqual(record["split"], "train")
        self.assertEqual(record["image_path"], "external/AluCan/a.jpg")
        self.assertEqual(record["objects"][0]["class_name"], "metal_can")
        self.assertEqual(record["objects"][0]["bbox_xyxy"], [10, 10, 50, 90])
        self.assertEqual((record["width"], record["height"]), (100, 200))
        self.assertEqual(counts, {"no_box": 1, "several_boxes": 1, "phrase_disagrees": 1, "test_duplicate": 1,
                                  "kept_metal_can": 1, "kept_plastic_bottle": 0})

    def test_kaggle_merges_duplicate_boxes(self):
        manifest = self.manifest([("AluCan", "a.jpg", "metal_can", "h1")])
        detections = self.detections({"AluCan/a.jpg": [box([10, 10, 50, 90], "can", 0.7),
                                                       box([11, 10, 50, 91], "plastic bottle", 0.5)]})
        records, _ = kaggle_records(manifest, detections, set(), self.root)
        self.assertEqual(len(records), 1)

    def test_kaggle_caps_per_class_reproducibly(self):
        rows = [("AluCan", f"{i}.jpg", "metal_can", f"h{i}") for i in range(10)]
        detections = self.detections({f"AluCan/{i}.jpg": [box([10, 10, 50, 90], "can")] for i in range(10)})
        first, counts = kaggle_records(self.manifest(rows), detections, set(), self.root, per_class=3)
        second, _ = kaggle_records(self.manifest(rows), detections, set(), self.root, per_class=3)
        self.assertEqual(len(first), 3)
        self.assertEqual([r["image_id"] for r in first], [r["image_id"] for r in second])
        self.assertEqual(counts["kept_metal_can"], 3)


class CropTest(unittest.TestCase):
    def test_crop_grows_and_reexpresses(self):
        crop, inside = crop_around([40, 40, 60, 80], [], 100, 100)
        self.assertEqual(crop, [35, 30, 65, 90])
        self.assertEqual(inside, [5, 10, 25, 50])

    def test_crop_clamps_at_edge(self):
        crop, inside = crop_around([0, 0, 20, 20], [], 100, 100)
        self.assertEqual(crop, [0, 0, 25, 25])
        self.assertEqual(inside, [0, 0, 20, 20])
        self.assertTrue(all(0 <= v <= 25 for v in inside))

    def test_crop_drops_shelf_container(self):
        self.assertIsNone(crop_around([40, 40, 60, 80], [[36, 31, 40, 40]], 100, 100))
        self.assertIsNotNone(crop_around([40, 40, 60, 80], [[40, 40, 60, 79]], 100, 100))
        self.assertIsNotNone(crop_around([40, 40, 60, 80], [[0, 0, 10, 10]], 100, 100))


if __name__ == "__main__":
    unittest.main()


class DraftLabelTest(unittest.TestCase):
    def test_draft_lines_merge_duplicates_and_normalise(self):
        from bcrs_vision.grounding_labels import draft_yolo_lines
        boxes = [{"bbox_xyxy": [0, 0, 10, 20], "class_name": "metal_can", "score": 0.9},
                 {"bbox_xyxy": [0, 0, 10, 19], "class_name": "plastic_bottle", "score": 0.5},  # same item
                 {"bbox_xyxy": [50, 0, 70, 40], "class_name": None, "score": 0.4}]
        lines, unsure = draft_yolo_lines(boxes, width=100, height=40)
        self.assertEqual(lines, ["1 0.050000 0.250000 0.100000 0.500000",
                                 "0 0.600000 0.500000 0.200000 1.000000"])
        # A phrase naming neither or both classes becomes a bottle draft, flagged for review.
        self.assertEqual(unsure, [1])
