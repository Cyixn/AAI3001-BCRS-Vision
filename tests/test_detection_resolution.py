import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_detection_resolution import compare, image_payload


class ResolutionComparisonTest(unittest.TestCase):
    def test_missing_images_or_labels_fail_before_model_load(self):
        with tempfile.TemporaryDirectory() as folder, patch('compare_detection_resolution.UltralyticsDetector') as model:
            root=Path(folder)
            with self.assertRaisesRegex(ValueError,'No images'):
                compare(root,Path('unused.pt'))
            Image.new('RGB',(200,100)).save(root/'item.png')
            with self.assertRaisesRegex(ValueError,'Missing annotation'):
                compare(root,Path('unused.pt'),labels=root/'labels')
            model.assert_not_called()

    def test_comparison_uses_bulk_path_excludes_warmup_and_scores_each_stage(self):
        calls=[]
        class Detector:
            def __init__(self,*args,**kwargs):
                self.size=kwargs['bulk_imgsz'];self.turn=0
                self.assertions=kwargs
            def predict(self,payload,**options):
                calls.append((self.size,options));self.turn+=1
                box={'class_name':'metal_can','confidence':.9,'bbox_xyxy':[50,25,150,75]}
                return {'detections':[box],'inference_ms':self.turn*10,
                        'diagnostics':{'stages':{'full_frame':[box],'displayed':[box]}}}
        with tempfile.TemporaryDirectory() as folder, patch('compare_detection_resolution.UltralyticsDetector',Detector):
            root=Path(folder);images=root/'images';labels=root/'labels';images.mkdir();labels.mkdir()
            Image.new('RGB',(200,100)).save(images/'item.PNG')
            (labels/'item.txt').write_text('1 0.5 0.5 0.5 0.5\n')
            report=compare(images,Path('unused.pt'),labels=labels,repeats=2,mode='live-step')
            for run in report['runs']:
                self.assertEqual(run['summary']['median_image_inference_ms'],25)
                self.assertEqual(run['summary']['recall'],1)
                self.assertEqual(run['summary']['extra'],0)
                self.assertEqual(run['rows'][0]['stage_matches']['full_frame']['correct'],1)
                self.assertEqual(run['rows'][0]['missed'],0)
                self.assertEqual(run['rows'][0]['stage_matches']['full_frame']['missed'],0)
            self.assertEqual([size for size,_ in calls],[960]*3+[1280]*3)
            self.assertTrue(all(options=={'bulk':True,'fast':True,'search':0} for _,options in calls))
            report=compare(images,Path('unused.pt'),sizes=[960],repeats=1)
            self.assertNotIn('recall',report['runs'][0]['summary'])
            self.assertEqual(calls[-1][1],{'bulk':True,'fast':False})

    def test_live_pixels_are_capped_but_still_pixels_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'portrait.jpg';Image.new('RGB',(1200,2400)).save(path)
            self.assertEqual(image_payload(path,'live-step')[1],(960,1920))
            self.assertEqual(image_payload(path,'still')[1],(1200,2400))


if __name__=='__main__':
    unittest.main()
