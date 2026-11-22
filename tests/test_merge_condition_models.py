from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_condition_models import merge
from bcrs_vision.condition_preview import CLASSES, ConditionPreview, condition_model


class MergeConditionModelsTests(unittest.TestCase):
    def checkpoint(self, model, **extra):
        return {"state_dict": model.state_dict(), "classes": list(CLASSES), "public_only": True, **extra}

    def test_merged_heads_reproduce_the_separate_models(self):
        torch.manual_seed(3001)
        bottle = condition_model().eval()
        can = condition_model().eval()
        can.features.load_state_dict(bottle.features.state_dict())  # frozen bottle backbone
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            torch.save(self.checkpoint(bottle, temperature=1.25), folder / "bottle.pt")
            torch.save(self.checkpoint(can, container_class="metal_can"), folder / "can.pt")
            torch.save(merge(folder / "bottle.pt", folder / "can.pt"), folder / "shared.pt")
            shared = ConditionPreview(folder / "shared.pt")
        self.assertEqual(shared.supported_classes, ["plastic_bottle", "metal_can"])
        self.assertEqual(shared.heads["plastic_bottle"], (0, 1.25, .8))
        images = torch.randn(3, 3, 192, 192)
        with torch.no_grad():
            logits = shared.model(images)
            torch.testing.assert_close(logits[:, 0], bottle(images))
            torch.testing.assert_close(logits[:, 1], can(images))

    def test_refuses_a_can_head_trained_on_a_different_backbone(self):
        torch.manual_seed(3001)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            torch.save(self.checkpoint(condition_model()), folder / "bottle.pt")
            torch.save(self.checkpoint(condition_model(), container_class="metal_can"), folder / "can.pt")
            with self.assertRaisesRegex(ValueError, "Backbones differ"):
                merge(folder / "bottle.pt", folder / "can.pt")
            with self.assertRaisesRegex(ValueError, "metal_can"):
                merge(folder / "bottle.pt", folder / "bottle.pt")


if __name__ == "__main__":
    unittest.main()
