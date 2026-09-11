import unittest

from bcrs_vision.data.splitting import assign_splits


class SplittingTests(unittest.TestCase):
    def test_shared_container_and_session_never_cross_splits(self):
        records = [
            {"image_id": "A", "session_id": "S1", "container_ids": ["C1"]},
            {"image_id": "B", "session_id": "S1", "container_ids": ["C2"]},
            {"image_id": "C", "session_id": "S2", "container_ids": ["C2"]},
            {"image_id": "D", "session_id": "S3", "container_ids": ["C3"]},
        ]
        output = assign_splits(records, seed=12)
        by_id = {record["image_id"]: record["split"] for record in output}
        self.assertEqual(by_id["A"], by_id["B"])
        self.assertEqual(by_id["B"], by_id["C"])

    def test_assignment_is_deterministic(self):
        records = [
            {"image_id": str(index), "session_id": f"S{index}", "container_ids": [f"C{index}"]}
            for index in range(20)
        ]
        self.assertEqual(assign_splits(records, seed=9), assign_splits(records, seed=9))

    def test_ratios_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            assign_splits([{"image_id": "A"}], train_ratio=0.8, val_ratio=0.2, test_ratio=0.2)

    def test_largest_split_wins_first_tie(self):
        records = [{"image_id": "A", "session_id": "S1", "container_ids": ["C1"]}]
        self.assertEqual(assign_splits(records)[0]["split"], "train")


if __name__ == "__main__":
    unittest.main()
