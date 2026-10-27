from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_gdino_runs import verdict  # noqa: E402


def run(bottle, can):
    return {"correct_by_class": {"plastic_bottle": bottle, "metal_can": can}}


class VerdictTest(unittest.TestCase):
    def test_pass_needs_two_more_cans_and_at_most_one_bottle_lost(self):
        base = [run(16, 6), run(12, 17), run(17, 7)]  # medians 16 / 7
        self.assertTrue(verdict(base, [run(15, 9), run(15, 9), run(15, 9)])["pass"])
        self.assertFalse(verdict(base, [run(16, 8), run(16, 8), run(16, 8)])["pass"])
        self.assertFalse(verdict(base, [run(14, 18), run(14, 18), run(14, 18)])["pass"])
        result = verdict(base, [run(15, 9)] * 3)
        self.assertEqual(result["median_base"], {"plastic_bottle": 16, "metal_can": 7})


if __name__ == "__main__":
    unittest.main()
