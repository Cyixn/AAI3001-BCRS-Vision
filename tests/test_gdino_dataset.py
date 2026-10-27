from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_container_gdino_dataset import balance_cans, base_records, leak_problems  # noqa: E402


def v1_record(image_id, split, container, class_name="plastic_bottle"):
    return {"image_id": image_id, "image_path": f"interim/{image_id}.jpg", "split": split, "width": 10,
            "height": 10, "container_ids": [container], "session_id": f"s-{split}",
            "objects": [{"class_name": class_name, "bbox_xyxy": [1, 1, 5, 5], "container_id": container}]}


def queue_row(image_id, group, status="checked", class_name="metal_can"):
    return {"image_id": image_id, "image_path": f"interim/{image_id}.jpg", "group": group, "status": status,
            "class_name": class_name, "bbox_xyxy": [1, 1, 5, 5], "width": 10, "height": 10,
            "collector_id": "C05", "container_id": None, "pilot_image_id": None}


class BaseRecordsTest(unittest.TestCase):
    def test_base_adds_new_checked_rows_train_only(self):
        v1 = [v1_record("A", "test", "C02-t019"), v1_record("B", "val", "C01-001"), v1_record("Q1", "train", "C03-001")]
        queue = [queue_row("Q1", "C03-001"), queue_row("Q2", "C02-t019"), queue_row("Q3", "C05-t001"),
                 queue_row("Q4", "C05-t002", status="pending"), queue_row("Q5", "C01-001"),
                 queue_row("Q6", "bc-777")]
        records = base_records(v1, queue, excluded_barcodes={"777"})
        added = [r for r in records if r["image_id"] not in {"A", "B", "Q1"}]
        self.assertEqual([r["image_id"] for r in added], ["Q3"])
        self.assertEqual(added[0]["split"], "train")
        self.assertEqual(added[0]["objects"][0]["class_name"], "metal_can")
        self.assertEqual(len(records), 4)


class BalanceTest(unittest.TestCase):
    def test_balance_cans_unique_ids(self):
        records = [v1_record("can", "train", "c", "metal_can")] + \
                  [v1_record(f"b{i}", "train", f"b{i}") for i in range(6)] + [v1_record("t", "test", "t", "metal_can")]
        balanced = balance_cans(records)
        train = [r for r in balanced if r["split"] == "train"]
        cans = sum(o["class_name"] == "metal_can" for r in train for o in r["objects"])
        self.assertGreaterEqual(cans / sum(len(r["objects"]) for r in train), 1 / 3)
        self.assertEqual(len({r["image_id"] for r in balanced}), len(balanced))
        self.assertEqual([r for r in balanced if r["split"] == "test"], [records[-1]])


class LeakTest(unittest.TestCase):
    def test_leak_problems_flags_shared_hash_and_container(self):
        records = [v1_record("a", "train", "x"), v1_record("b", "test", "y"), v1_record("c", "train", "y")]
        problems = leak_problems(records, {"a": "h1", "b": "h1", "c": "h2"})
        self.assertTrue(any("sha256" in p for p in problems))
        self.assertTrue(any("y" in p for p in problems))
        self.assertEqual(leak_problems(records[:2], {"a": "h1", "b": "h2"}), [])


if __name__ == "__main__":
    unittest.main()
