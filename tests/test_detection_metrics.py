from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_detection_metrics import match_boxes, summarise  # noqa: E402


class DetectionMetricsTest(unittest.TestCase):
    def test_match_prefers_confident_boxes_and_flags_wrong_class(self):
        truths = [(1, [0, 0, 10, 20]), (0, [50, 0, 60, 40])]
        preds = [(1, 0.9, [0, 0, 10, 16]),    # can, IoU 0.8 -> TP
                 (1, 0.8, [0, 0, 10, 20]),    # duplicate on the same can -> FP
                 (1, 0.7, [50, 0, 60, 40])]   # can over the bottle -> FP, bottle FN, wrong class
        result = match_boxes(truths, preds, conf=0.5)
        self.assertEqual(result["tp"], [0, 1])
        self.assertEqual(result["fp"], [0, 2])
        self.assertEqual(result["fn"], [1, 0])
        self.assertEqual(result["wrong_class"], 1)
        self.assertAlmostEqual(result["ious"][0], 0.8)

    def test_confidence_threshold_drops_boxes(self):
        result = match_boxes([(0, [0, 0, 10, 10])], [(0, 0.2, [0, 0, 10, 10])], conf=0.3)
        self.assertEqual((result["tp"], result["fn"]), ([0, 0], [1, 0]))

    def test_summary_formulas(self):
        # TP 6, FP 2, FN 4.
        stats = summarise(tp=6, fp=2, fn=4, ious=[0.5, 1.0])
        self.assertAlmostEqual(stats["precision"], 0.75)
        self.assertAlmostEqual(stats["recall"], 0.6)
        self.assertAlmostEqual(stats["f1"], 2 * 6 / (2 * 6 + 2 + 4))
        self.assertAlmostEqual(stats["dice_loss"], 1 - stats["f1"])
        self.assertAlmostEqual(stats["tversky_loss"], 1 - 6 / (6 + 0.3 * 2 + 0.7 * 4))
        self.assertAlmostEqual(stats["mean_iou"], 0.75)
        self.assertAlmostEqual(stats["mean_box_dice"], (2 * 0.5 / 1.5 + 1.0) / 2)


if __name__ == "__main__":
    unittest.main()
