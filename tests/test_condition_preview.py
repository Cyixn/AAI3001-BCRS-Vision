import io
import threading
import unittest
from PIL import Image
import numpy as np
import torch

from bcrs_vision.condition_preview import ConditionPreview, ConditionModels, crop_region, condition_transform


class ConditionTests(unittest.TestCase):
    def test_mixed_batches_route_to_their_own_models_and_keep_indexes(self):
        calls=[]
        class Model:
            def __init__(self,category,label):self.container_class=category;self.label=label
            def predict(self,image,regions,classes):
                calls.append((self.container_class,regions,classes))
                return {'model':self.container_class,'observations':[{'label':self.label,'region':r,'index':i} for i,r in enumerate(regions)]}
        models=ConditionModels(Model('plastic_bottle','intact'),Model('metal_can','crushed'))
        regions=[[0,0,.3,1],[.3,0,.6,1],[.6,0,1,1]]
        result=models.predict(b'pixels',regions,['metal_can','plastic_bottle','unknown'])
        self.assertEqual([o['label'] for o in result['observations']],['crushed','intact','unclear'])
        self.assertEqual([o['index'] for o in result['observations']],[0,1,2])
        self.assertEqual(calls[0],('plastic_bottle',[regions[1]],['plastic_bottle']))
        self.assertEqual(calls[1],('metal_can',[regions[0]],['metal_can']))
        with self.assertRaises(ValueError):models.predict(b'',regions,['metal_can'])

    def test_can_model_accepts_cans_and_abstains_for_bottles(self):
        model=self.model([0,4]);model.container_class='metal_can'
        result=model.predict(self.image(),[[0,0,1,1],[0,0,1,1]],['metal_can','plastic_bottle'])
        self.assertEqual([o['label'] for o in result['observations']],['crushed','unclear'])
        self.assertEqual(result['scope'],'metal_can_shape_not_all_damage')

    def test_onnx_can_uses_exported_logits_temperature_and_same_response_contract(self):
        model = self.model([9, 0]); model.container_class = 'metal_can'
        model.temperature = 2
        class Session:
            def run(self, outputs, inputs):
                self.batch_shape = inputs['images'].shape
                return [np.array([[0., 4.]], dtype=np.float32)]
        model.session = Session()
        result = model.predict(self.image(), [[0,0,1,1]], ['metal_can'])
        item = result['observations'][0]
        self.assertEqual(model.session.batch_shape, (1,3,192,192))
        self.assertEqual(item['container_class'], 'metal_can')
        self.assertEqual(item['label'], 'crushed')
        self.assertAlmostEqual(item['probabilities']['crushed'], .880797, places=5)

    def test_shared_model_scores_each_type_with_its_own_head_in_one_pass(self):
        model = self.model(None)
        model.heads = {'plastic_bottle': (0, 1., .8), 'metal_can': (1, 2., .8)}
        model.supported_classes = list(model.heads)
        batches = []
        # Bottle head says intact, can head says crushed (4 / temperature 2).
        model.model = lambda tensor: (batches.append(len(tensor)), torch.tensor([[[4., 0.], [0., 4.]]]*len(tensor)))[1]
        routed = ConditionModels(model)
        self.assertEqual(routed.supported_classes, ['plastic_bottle', 'metal_can'])
        result = routed.predict(self.image(), [[0,0,1,1]]*3, ['metal_can', 'plastic_bottle', 'unknown'])
        labels = [(o['container_class'], o['label']) for o in result['observations']]
        self.assertEqual(labels, [('metal_can','crushed'), ('plastic_bottle','intact'), ('unknown','unclear')])
        self.assertAlmostEqual(result['observations'][0]['probabilities']['crushed'], .880797, places=5)
        self.assertEqual(batches, [2])  # one backbone pass for both types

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
