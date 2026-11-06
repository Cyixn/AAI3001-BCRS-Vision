from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_detection_metrics import (  # noqa: E402
    average_precision, bootstrap_f1, match_boxes, pick_recipe, pipeline_recipes, read_split, recheck_preds, score_split, seed_table, summarise, wilson)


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

    def test_either_class_counts_each_item_boxed_by_any_class_once(self):
        truths = [(0, [0, 0, 10, 40]), (1, [50, 0, 60, 20]), (1, [100, 0, 110, 20])]
        preds = [(1, 0.9, [0, 0, 10, 40]),    # can box on the bottle: found, wrong class
                 (0, 0.8, [0, 0, 10, 40]),    # bottle box on the same bottle: not a second find
                 (1, 0.7, [50, 0, 60, 20])]   # the first can; the second can is missed
        self.assertEqual(match_boxes(truths, preds, conf=0.5)["either_class_tp"], 2)

    def test_split_reports_either_class_recall_with_wilson_interval(self):
        images = [{"truths": [(0, [0, 0, 10, 40])], "preds": [(1, 0.9, [0, 0, 10, 40])]},
                  {"truths": [(1, [0, 0, 10, 20])], "preds": []}]
        overall = score_split(images, conf=0.5)["overall"]
        self.assertAlmostEqual(overall["either_class_recall"], 0.5)
        self.assertEqual(overall["either_class_recall_ci95"], list(wilson(1, 2)))
        self.assertEqual(overall["recall_ci95"], list(wilson(0, 2)))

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


class IntervalTest(unittest.TestCase):
    def test_wilson_matches_reference_values(self):
        # 34/35 is reported as 0.85-0.99 in detection-metrics-2026-11-05.md.
        low, high = wilson(34, 35)
        self.assertAlmostEqual(low, 0.8547, places=3)
        self.assertAlmostEqual(high, 0.9949, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))

    def test_bootstrap_f1_interval_brackets_the_point_estimate_and_is_repeatable(self):
        images = [{"truths": [(0, [0, 0, 10, 10])], "preds": [(0, 0.9, [0, 0, 10, 10])]}] * 8 + \
                 [{"truths": [(0, [0, 0, 10, 10])], "preds": []}] * 2
        low, high = bootstrap_f1(images, conf=0.5, resamples=500, seed=1)
        self.assertLessEqual(low, 2 * 8 / (2 * 8 + 2))
        self.assertGreaterEqual(high, 2 * 8 / (2 * 8 + 2))
        self.assertLess(low, high)
        self.assertEqual((low, high), bootstrap_f1(images, conf=0.5, resamples=500, seed=1))


class SeedTableTest(unittest.TestCase):
    def report(self):
        def model(val_f1, test_f1, test_map):
            return {"splits": {"val": {"operating": {"overall": {"f1": val_f1}},
                                       "ultralytics": {"nms_iou0.7 (app default)": {"map50_95": 0.5}}},
                               "test": {"operating": {"overall": {"f1": test_f1}},
                                        "ultralytics": {"nms_iou0.7 (app default)": {"map50_95": test_map}}}}}
        return {"models": {"a s1": model(0.9, 0.95, 0.8), "a s2": model(0.5, 0.70, 0.6), "a s3": model(0.8, 0.90, 0.7),
                           "b s1": model(0.85, 0.99, 0.9), "b s2": model(0.85, 0.60, 0.5), "b s3": model(0.84, 0.61, 0.5)}}

    def test_seed_table_takes_the_median_of_each_recipe(self):
        table = seed_table(self.report(), {"a": ["a s1", "a s2", "a s3"], "b": ["b s1", "b s2", "b s3"]})
        self.assertEqual(table["a"]["test"]["f1"], {"median": 0.90, "min": 0.70, "max": 0.95, "values": [0.95, 0.70, 0.90]})
        self.assertEqual(table["b"]["test"]["map50_95"]["median"], 0.5)

    def test_seed_table_accepts_custom_metric_readers(self):
        table = seed_table(self.report(), {"a": ["a s1", "a s2", "a s3"]},
                           metrics={"double_f1": lambda split: 2 * split["operating"]["overall"]["f1"]})
        self.assertEqual(set(table["a"]["test"]), {"double_f1"})
        self.assertAlmostEqual(table["a"]["test"]["double_f1"]["median"], 1.8)

    def test_recipe_is_picked_by_median_on_val_not_by_its_best_seed(self):
        table = seed_table(self.report(), {"a": ["a s1", "a s2", "a s3"], "b": ["b s1", "b s2", "b s3"]})
        # a's best seed (0.9) beats b's, but b's median val F1 (0.85) beats a's (0.8).
        self.assertEqual(pick_recipe(table, split="val", metric="f1"), "b")


class PipelineRecipesTest(unittest.TestCase):
    def test_detector_seed_is_paired_with_the_check_of_the_same_seed_whatever_the_order(self):
        recipes = pipeline_recipes(["seed3003", "seed3001", "seed3002"])
        self.assertEqual(recipes["mix25 + box check"],
                         ["mix25 s3001 + seed3001", "mix25 s3002 + seed3002", "mix25 s3003 + seed3003"])

    def test_each_check_version_gets_its_own_recipe_and_the_retrained_detector_is_included(self):
        checkers = [f"{v}/seed{s}" for v in ("box-type-v1", "box-type-v2-real") for s in (3001, 3002, 3003)]
        recipes = pipeline_recipes(checkers)
        self.assertEqual(recipes["mix25-neg-real + box-type-v2-real"],
                         ["mix25-neg-real s3001 + box-type-v2-real/seed3001",
                          "mix25-neg-real s3002 + box-type-v2-real/seed3002",
                          "mix25-neg-real s3003 + box-type-v2-real/seed3003"])
        self.assertIn("negatives + box-type-v1", recipes)
        self.assertEqual(recipes["mix25-neg-real + none"][0], "mix25-neg-real s3001 + none")

    def test_the_larger_yolo26s_detector_is_its_own_recipe(self):
        recipes = pipeline_recipes(["box-type-v2-real/seed3001", "box-type-v2-real/seed3002", "box-type-v2-real/seed3003"])
        self.assertEqual(recipes["mix25-neg-real-26s + box-type-v2-real"][2],
                         "mix25-neg-real-26s s3003 + box-type-v2-real/seed3003")


class ReadSplitTest(unittest.TestCase):
    def test_keep_reads_only_the_named_photos(self):
        import tempfile
        from PIL import Image

        root = Path(tempfile.mkdtemp())
        (root / "images").mkdir()
        (root / "labels").mkdir()
        for stem in ("S4-A-1", "S5-A-1"):
            Image.new("RGB", (200, 100)).save(root / "images" / f"{stem}.jpg")
            (root / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        rows = read_split(root / "images", root / "labels", keep=lambda stem: stem.startswith("S5"))
        self.assertEqual([(p.stem, t) for p, t in rows], [("S5-A-1", [(0, [50.0, 25.0, 150.0, 75.0])])])


class RecheckPredsTest(unittest.TestCase):
    def test_crop_check_relabels_and_merges_tuple_predictions(self):
        box = [0, 0, 10, 30]
        can = {"plastic_bottle": 0.1, "metal_can": 0.85, "other": 0.05}
        self.assertEqual(recheck_preds([(0, 0.9, box), (1, 0.8, box)], [can, can], threshold=0.5),
                         [(1, 0.9, box)])


class AveragePrecisionTest(unittest.TestCase):
    def test_perfect_ranking_gives_one(self):
        images = [{"truths": [(0, [0, 0, 10, 10])], "preds": [(0, 0.9, [0, 0, 10, 10]), (0, 0.1, [50, 50, 60, 60])]}]
        self.assertAlmostEqual(average_precision(images, 0), 1.0)

    def test_false_box_ranked_first_halves_precision_at_the_hit(self):
        # Ranked: FP then TP -> precision 0.5 at recall 1; all-point interpolated AP = 0.5.
        images = [{"truths": [(0, [0, 0, 10, 10])], "preds": [(0, 0.9, [50, 50, 60, 60]), (0, 0.5, [0, 0, 10, 10])]}]
        self.assertAlmostEqual(average_precision(images, 0), 0.5)

    def test_missed_item_caps_recall(self):
        images = [{"truths": [(1, [0, 0, 10, 10]), (1, [20, 0, 30, 10])], "preds": [(1, 0.9, [0, 0, 10, 10])]}]
        self.assertAlmostEqual(average_precision(images, 1), 0.5)


if __name__ == "__main__":
    unittest.main()
