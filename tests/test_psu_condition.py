import sys
import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_psu_condition import group_similar
from bcrs_vision.condition_preview import ConditionPreview
from train_can_condition import run


class PSUConditionTest(unittest.TestCase):
    def test_training_rejects_group_leakage_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest=root/'manifest.json'
            manifest.write_text(json.dumps({'container_class':'metal_can','records':[
                {'split':split,'capture_group':'same-can'} for split in ('train','validation','test')]}))
            with self.assertRaisesRegex(ValueError,'Group leakage'):
                run(manifest,root/'output')

    def test_near_duplicates_group_transitively_across_source_splits(self):
        rows = [{"source_split": "train"}, {"source_split": "train"}, {"source_split": "test"}]
        groups = group_similar(rows, [0, 1, 3], distance=1)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len({r["capture_group"] for r in rows}), 1)

    def test_can_checkpoint_cannot_silently_replace_bottle_model(self):
        checkpoint = {"classes": ["intact", "crushed"], "public_only": True, "container_class": "metal_can"}
        with patch("torch.load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "container class"):
                ConditionPreview(Path("unused.pt"))
        with patch("torch.load", return_value={**checkpoint, "state_dict": {}}), \
             patch("bcrs_vision.condition_preview.condition_model"):
            model = ConditionPreview(Path("unused.pt"), container_class="metal_can")
            self.assertEqual(model.container_class, "metal_can")

    def test_checkpoint_must_say_whether_it_is_public_only(self):
        checkpoint = {"classes": ["intact", "crushed"], "container_class": "metal_can", "state_dict": {}}
        with patch("torch.load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "public-only"):
                ConditionPreview(Path("unused.pt"), container_class="metal_can")
        with patch("torch.load", return_value={**checkpoint, "public_only": False}), \
             patch("bcrs_vision.condition_preview.condition_model"):
            model = ConditionPreview(Path("unused.pt"), container_class="metal_can")
            self.assertFalse(model.public_only)


if __name__ == "__main__":
    unittest.main()
