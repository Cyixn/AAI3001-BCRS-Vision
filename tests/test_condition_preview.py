import io
import threading
import unittest
from PIL import Image
import numpy as np
import torch

from bcrs_vision.condition_preview import ConditionPreview, crop_region, condition_transform


class ConditionTests(unittest.TestCase):
    def model(self, logits):
        model = ConditionPreview.__new__(ConditionPreview)
        model.transform = condition_transform()
        model.model = lambda tensor: torch.tensor([logits]*len(tensor))
        model.lock = threading.Lock()
        model.model_name = "test-public-pilot"
        model.threshold = .8
        model.temperature = 1
        return model

    def image(self):
        noise = np.random.default_rng(3001).integers(0, 255, (250, 400, 3), dtype=np.uint8)
        data = io.BytesIO(); Image.fromarray(noise).save(data, format="PNG")
        return data.getvalue()

    def test_small_can_and_faint_regions_abstain_without_model_calls(self):
        model = self.model([0, 8])
        model.model = lambda _: self.fail("Unsupported crops must not reach the classifier")
        result = model.predict(self.image(), [[0, 0, .05, .1], [0, 0, 1, 1]], ["plastic_bottle", "metal_can"])
        self.assertEqual([x["label"] for x in result["observations"]], ["unclear", "unclear"])
        payload = io.BytesIO(); Image.new("RGB", (400, 250), "white").save(payload, format="PNG")
        self.assertIn("faint", model.predict(payload.getvalue(), [[0, 0, 1, 1]], ["plastic_bottle"])["observations"][0]["reason"])

    def test_scores_are_real_probabilities_and_uncertain_logits_abstain(self):
        result = self.model([1, 1.1]).predict(self.image(), [[0, 0, 1, 1]], ["plastic_bottle"])
        item = result["observations"][0]
        self.assertEqual(item["label"], "unclear")
        self.assertAlmostEqual(item["confidence"], .524979, places=5)
        result = self.model([0, 4]).predict(self.image(), [[0, 0, 1, 1]], ["plastic_bottle"])
        self.assertEqual(result["observations"][0]["label"], "crushed")
        self.assertTrue(result["experimental"])

    def test_invalid_coordinates_rejected_before_crop(self):
        for region in [[0, 0, float("nan"), 1], [0, 0, 2, 1], [.5, 0, .1, 1], None]:
            with self.assertRaises(ValueError): crop_region(Image.new("RGB", (400, 250)), region)
        self.assertEqual(crop_region(Image.new("RGB", (400, 250)), [.5, 0, 1, 1]).size, (200, 250))

    def test_horizontal_crop_is_aligned_once_without_score_selection(self):
        model=self.model([4,0]); seen=[]; transform=model.transform
        model.transform=lambda image: (seen.append(image.size), transform(image))[1]
        result=model.predict(self.image(),[[0,0,1,1]],['plastic_bottle'])
        self.assertEqual(seen,[(250,400)])
        self.assertEqual(result['observations'][0]['label'],'intact')
        self.assertEqual(result['observations'][0]['region'],[0,0,1,1])


if __name__ == "__main__": unittest.main()
