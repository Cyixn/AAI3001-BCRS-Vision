import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import io
import random

import numpy as np
import torch

from bcrs_vision.closeup_data import (BoxRecord, CloseupDataset, background_records, fold_of, load_box_records,
                                      closeup_crop_box, public_records, simulate_closeup, split_fold)


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def v1_row(path, split, container, label="metal_can", box=(10, 10, 60, 90)):
    return {"image_path": path, "review_status": "reviewed", "split": split, "container_ids": [container],
            "width": 100, "height": 100,
            "objects": [{"class_name": label, "container_id": container, "bbox_xyxy": list(box)}]}


def queue_row(path, status, group, label="plastic_bottle", box=(5, 5, 50, 95)):
    return {"image_path": path, "status": status, "group": group, "class_name": label,
            "bbox_xyxy": list(box), "width": 100, "height": 100}


class LoadBoxRecordsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"
        self.root.mkdir()
        self.colour = 0

    def tearDown(self):
        self.tmp.cleanup()

    def image(self, rel, colour=None):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        self.colour += 1
        Image.new("RGB", (100, 100), colour or (self.colour, 0, 0)).save(path)
        return rel

    def load(self, v1=(), queue=(), c04=()):
        paths = []
        for name, rows in (("v1", v1), ("queue", queue), ("c04", c04)):
            p = self.root / f"{name}.jsonl"
            write_jsonl(p, rows)
            paths.append(p)
        return load_box_records(*paths, self.root)

    def test_pending_boxes_are_never_loaded(self):
        a, b = self.image("i/a.png"), self.image("i/b.png")
        records = self.load(queue=[queue_row(a, "pending", "G1"), queue_row(b, "checked", "G2")])
        self.assertEqual([r.image_path for r in records], [b])

    def test_new_group_matching_test_container_goes_to_test(self):
        t, q = self.image("i/t.png"), self.image("i/q.png")
        records = self.load(v1=[v1_row(t, "test", "C04-Vida")], queue=[queue_row(q, "checked", "C04-Vida")])
        self.assertEqual({r.image_path: r.split for r in records}, {t: "test", q: "test"})

    def test_train_and_val_become_trainval(self):
        a, b = self.image("i/a.png"), self.image("i/b.png")
        records = self.load(v1=[v1_row(a, "train", "C01-001"), v1_row(b, "val", "C01-002")])
        self.assertEqual({r.split for r in records}, {"trainval"})

    def test_duplicate_image_in_test_is_dropped_from_trainval(self):
        t = self.image("i/t.png", colour=(9, 9, 9))
        copy = self.image("other/copy.png", colour=(9, 9, 9))
        records = self.load(v1=[v1_row(t, "test", "C02-001")], queue=[queue_row(copy, "checked", "C01-t002")])
        self.assertEqual([r.image_path for r in records], [t])

    def test_queue_rows_already_in_v1_are_skipped(self):
        a = self.image("i/a.png")
        records = self.load(v1=[v1_row(a, "train", "C01-001")], queue=[queue_row(a, "checked", "C01-001")])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].source, "v1")

    def test_queue_rows_with_moved_images_are_skipped(self):
        a = self.image("i/a.png")
        records = self.load(queue=[queue_row(a, "checked", "G1")], c04=[queue_row("old/gone.jpg", "checked", "G2")])
        self.assertEqual([r.image_path for r in records], [a])

    def test_check_folder_paths_are_rejected(self):
        c = self.image("check/webcam-closeup/metal_can__x.png")
        with self.assertRaisesRegex(ValueError, "check clips"):
            self.load(queue=[queue_row(c, "checked", "G1")])

    def test_unreviewed_v1_records_are_skipped(self):
        a = self.image("i/a.png")
        row = v1_row(a, "train", "C01-001"); row["review_status"] = "pending"
        self.assertEqual(self.load(v1=[row]), [])

    def test_fold_of_is_stable_and_in_range(self):
        names = [f"G{i}" for i in range(50)]
        self.assertEqual([fold_of(n) for n in names], [fold_of(n) for n in names])
        self.assertTrue(all(0 <= fold_of(n) < 5 for n in names))
        self.assertGreater(len({fold_of(n) for n in names}), 3)

    def test_background_crops_do_not_overlap_boxes(self):
        a = self.image("i/a.png")
        records = self.load(v1=[v1_row(a, "train", "C01-001", box=(0, 0, 50, 100))])
        crops = background_records(records, self.root, per_image=3)
        self.assertEqual(len(crops), 3)
        for crop in crops:
            x1, y1, x2, y2 = crop.bbox_xyxy
            self.assertGreaterEqual(x1, 50)
            self.assertEqual((crop.label, crop.split, crop.group), ("other", "trainval", "C01-001"))


class SimulateCloseupTests(unittest.TestCase):
    def photo(self):
        image = Image.new("RGB", (300, 300), (255, 0, 0))
        image.paste((0, 0, 255), (100, 50, 200, 250))
        return image

    def test_simulate_closeup_output_size(self):
        out = simulate_closeup(self.photo(), (100, 50, 200, 250), random.Random(1))
        self.assertEqual((out.size, out.mode), ((224, 224), "RGB"))

    def test_simulate_closeup_is_deterministic_for_seed(self):
        a = simulate_closeup(self.photo(), (100, 50, 200, 250), random.Random(7))
        b = simulate_closeup(self.photo(), (100, 50, 200, 250), random.Random(7))
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_simulate_closeup_stays_inside_box(self):
        for seed in range(20):
            out = simulate_closeup(self.photo(), (100, 50, 200, 250), random.Random(seed), colour=False)
            self.assertLess(np.asarray(out)[..., 0].mean(), 10, seed)

    def test_crop_box_is_square_inside_box_and_reaches_webcam_zoom(self):
        # A 0.70 centre square at 5-7 cm covers roughly 7-15% of a container's visible side.
        fractions = []
        for box in ((100, 50, 200, 250), (0, 0, 300, 100)):
            area = (box[2] - box[0]) * (box[3] - box[1])
            for seed in range(400):
                x1, y1, x2, y2 = closeup_crop_box(box, random.Random(seed))
                self.assertTrue(box[0] - 1e-6 <= x1 < x2 <= box[2] + 1e-6 and box[1] - 1e-6 <= y1 < y2 <= box[3] + 1e-6)
                self.assertLessEqual(max(x2 - x1, y2 - y1) / min(x2 - x1, y2 - y1), 1.1 + 1e-6)
                fractions.append((x2 - x1) * (y2 - y1) / area)
        self.assertLess(min(fractions), 0.10)
        self.assertGreaterEqual(min(fractions), 0.08 - 1e-6)
        self.assertGreater(sum(f < 0.2 for f in fractions) / len(fractions), 0.25)

    def test_simulate_closeup_varies_between_seeds(self):
        a = simulate_closeup(self.photo(), (100, 50, 200, 250), random.Random(1))
        b = simulate_closeup(self.photo(), (100, 50, 200, 250), random.Random(2))
        self.assertNotEqual(a.tobytes(), b.tobytes())


def record(path, label, group, source="v1"):
    return BoxRecord(path, (0.0, 0.0, 40.0, 40.0), label, group, "trainval", source, "0" * 64)


class FoldAndDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        Image.effect_noise((40, 40), 60).convert("RGB").save(self.root / "a.png")
        self.records = [record("a.png", ("plastic_bottle", "metal_can", "other")[i % 3], f"G{i}") for i in range(30)]
        self.public = [record(str(self.root / "a.png"), "metal_can", "public:x", "public")]

    def tearDown(self):
        self.tmp.cleanup()

    def test_public_records_never_in_validation_fold(self):
        for k in range(5):
            train, val = split_fold(self.records, self.public, k)
            self.assertFalse(any(r.source == "public" for r in val))
            self.assertIn(self.public[0], train)

    def test_fold_split_keeps_groups_together(self):
        records = self.records + [record("a.png", "metal_can", "G1")]
        for k in range(5):
            train, val = split_fold(records, [], k)
            self.assertFalse({r.group for r in train} & {r.group for r in val})
            self.assertEqual(len(train) + len(val), len(records))

    def test_eval_dataset_is_deterministic(self):
        data = CloseupDataset(self.records[:3], self.root, training=False)
        self.assertTrue(torch.equal(data[1][0], data[1][0]))
        self.assertEqual(data[1][1], 1)
        self.assertEqual(tuple(data[1][0].shape), (3, 224, 224))

    def test_training_dataset_changes_each_call(self):
        data = CloseupDataset(self.records[:1], self.root, training=True)
        self.assertFalse(torch.equal(data[0][0], data[0][0]))

    def test_training_copies_do_not_repeat_augmentations(self):
        import pickle
        data = CloseupDataset(self.records[:1], self.root, training=True)
        worker_a, worker_b = pickle.loads(pickle.dumps(data)), pickle.loads(pickle.dumps(data))
        torch.manual_seed(1); a = worker_a[0][0]
        torch.manual_seed(2); b = worker_b[0][0]
        self.assertFalse(torch.equal(a, b))

    def test_public_records_use_detected_box_and_drop_unboxed(self):
        manifest = {"records": [
            {"path": str(self.root / "a.png"), "label": "plastic_bottle", "sha256": "a" * 64, "split": "train",
             "bbox_xyxy": [5, 6, 20, 30]},
            {"path": str(self.root / "a.png"), "label": "metal_can", "sha256": "b" * 64, "split": "train",
             "bbox_xyxy": None}]}
        (r,) = public_records(manifest)
        self.assertEqual((r.label, r.bbox_xyxy), ("plastic_bottle", (5.0, 6.0, 20.0, 30.0)))

    def test_public_records_use_whole_image_and_label(self):
        manifest = {"records": [{"path": str(self.root / "a.png"), "label": "metal_can", "sha256": "f" * 64,
                                 "split": "train"}]}
        (r,) = public_records(manifest)
        self.assertEqual((r.label, r.source, r.bbox_xyxy), ("metal_can", "public", (0.0, 0.0, 40.0, 40.0)))


if __name__ == "__main__":
    unittest.main()
