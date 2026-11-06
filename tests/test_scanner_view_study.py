from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scanner_view_study import replay  # noqa: E402


def box(name, conf, xyxy, **view):
    return {"class_name": name, "confidence": conf, "bbox_xyxy": xyxy, **view}


class ReplayTest(unittest.TestCase):
    def row(self):
        can = box("metal_can", .5, [0, 0, 10, 30])
        lonely = box("plastic_bottle", .4, [50, 0, 60, 30], focused_view=True, search_view=4)
        return {"truths": [("metal_can", [0, 0, 10, 30])], "displayed": [can, lonely],
                "candidates": [can, lonely], "checks": None}

    def test_without_the_check_every_displayed_box_counts(self):
        self.assertEqual(replay([self.row()]), {"images": 1, "truth": 1, "correct": 1, "either_class": 1,
                                                           "extra": 1, "images_with_box": 1})

    def test_check_relabels_before_scoring(self):
        row = self.row()
        row["displayed"][0] = {**row["displayed"][0], "class_name": "plastic_bottle"}
        row["checks"] = [{"plastic_bottle": .1, "metal_can": .9, "other": 0},
                         {"plastic_bottle": .9, "metal_can": .1, "other": 0}]
        self.assertEqual(replay([row], check_threshold=.5)["correct"], 1)
        self.assertEqual(replay([row])["correct"], 0)


if __name__ == "__main__":
    unittest.main()
