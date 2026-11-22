import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bcrs_vision.detector_app import (
    DEFAULT_BULK_IMGSZ, UltralyticsDetector, _angled_barcode_views, _located_barcode_candidates, _unrotate_polygon, _complete_tile_box, _container_tiles, _analyse_frame, _average_hash, _barcode_matched_detections, _decode_zxing,
    _deduplicate_container_boxes, _exclude_face_boxes, _needs_rotated_view,
    _barcode_detail, _discovery_views, _prefer_face_free_container, _view_support, _select_refinement_crop, make_handler,
    manifest_weights,
)


def bare_detector():
    """A detector without loaded models; tests attach the parts they need."""
    detector = UltralyticsDetector.__new__(UltralyticsDetector)
    detector._bulk_imgsz = DEFAULT_BULK_IMGSZ
    detector._diagnostics = False
    detector._box_type = None
    detector._still_views = True
    detector._classes = None
    return detector


class FakeDetector:
    model_name = "fake.pt"

    def predict(self, image_bytes, *, fast=False, bulk=False, focus=None, search=None):
        self.last_search = search
        self.last_focus = focus
        self.last_image = image_bytes
        self.last_fast = fast
        self.last_bulk = bulk
        return {
            "width": 100,
            "height": 200,
            "inference_ms": 4.2,
            "detections": [{
                "class_id": 1,
                "class_name": "metal_can",
                "confidence": 0.91,
                "bbox_xyxy": [10, 20, 80, 190],
                "appearance_hash": "0123456789abcdef",
            }],
            "frame_quality": {"usable": True, "blur_score": 99.0, "brightness": 128.0, "reasons": []},
            "barcodes": [{"value": "9551234567890", "type": "EAN_13", "bbox_xyxy": [12, 40, 50, 80]}],
        }


class BarcodeAssociationTests(unittest.TestCase):
    def test_progressive_search_recovers_a_sideways_bottle_with_source_geometry(self):
        from unittest.mock import patch, Mock
        from io import BytesIO
        from PIL import Image
        detector = bare_detector()
        detector._confidence=.1; detector._display_confidence=.3
        detector._bulk_imgsz=1280; detector._diagnostics=True
        detector._device='cpu'; detector._face_detector=None; detector._lock=threading.Lock()
        empty=SimpleNamespace(boxes=[],names={0:'plastic_bottle'})
        box=SimpleNamespace(conf=SimpleNamespace(item=lambda:.8), cls=SimpleNamespace(item=lambda:0),
            xyxy=[SimpleNamespace(tolist=lambda:[100,200,300,900])])
        found=SimpleNamespace(boxes=[box],names={0:'plastic_bottle'})
        detector._model=SimpleNamespace(predict=Mock(side_effect=[[empty],[found]]))
        payload=BytesIO();Image.new('RGB',(1280,720)).save(payload,format='PNG')
        with patch('bcrs_vision.detector_app._detect_faces',return_value=[]):
            result=detector.predict(payload.getvalue(),fast=True,bulk=True,search=0)
        self.assertEqual(detector._model.predict.call_count,2)
        self.assertEqual(result['detections'][0]['bbox_xyxy'],[380,100,1080,300])
        self.assertEqual(result['detections'][0]['confidence'],.8)
        self.assertTrue(result['detections'][0]['focused_view'])
        self.assertEqual(detector._model.predict.call_args_list[0].kwargs['imgsz'],1280)
        self.assertEqual(detector._model.predict.call_args_list[1].kwargs['imgsz'],640)
        self.assertEqual(result['diagnostics']['counts']['full_frame'],0)
        self.assertEqual(result['diagnostics']['counts']['displayed'],1)
        self.assertEqual(len(result['search_regions']),result['search_views'])
        self.assertEqual(result['search_regions'][0],[0,0,1,1])
        self.assertTrue(all(0<=v<=1 for region in result['search_regions'] for v in region))

    def test_diagnostics_distinguish_duplicate_merging_from_display_filtering(self):
        from unittest.mock import patch, Mock
        from io import BytesIO
        from PIL import Image
        detector=bare_detector()
        detector._confidence=.1;detector._display_confidence=.1;detector._diagnostics=True
        detector._device='cpu';detector._face_detector=None;detector._lock=threading.Lock()
        def box(coords,score):
            return SimpleNamespace(conf=SimpleNamespace(item=lambda:score),cls=SimpleNamespace(item=lambda:0),
                                   xyxy=[SimpleNamespace(tolist=lambda:coords)])
        result=SimpleNamespace(names={0:'plastic_bottle'},boxes=[
            box([100,100,300,900],.8),box([110,110,300,900],.7),box([600,100,700,500],.2)])
        detector._model=SimpleNamespace(predict=Mock(return_value=[result]))
        payload=BytesIO();Image.new('RGB',(1000,1000)).save(payload,format='PNG')
        with patch('bcrs_vision.detector_app._detect_faces',return_value=[]):
            response=detector.predict(payload.getvalue(),fast=True,bulk=True)
            detector._diagnostics=False
            ordinary=detector.predict(payload.getvalue(),fast=True,bulk=True)
        self.assertEqual(response['diagnostics']['counts'],{'full_frame':3,'mapped_candidates':3,
                         'face_filtered':3,'refined':3,'merged':2,'displayed':1})
        self.assertEqual(response['diagnostics']['display_confidence'],.3)
        self.assertEqual(response['diagnostics']['full_frame_imgsz'],960)
        self.assertNotIn('diagnostics',ordinary)
        self.assertEqual(response['detections'],ordinary['detections'])

    def still_with_box_in(self, calls_with_box, confidence, size=(1000, 700),
                          still_views=True, **mode):
        """Run a bulk still where the model finds one box only on the given call numbers (1 = full frame)."""
        from unittest.mock import patch
        from io import BytesIO
        from PIL import Image
        detector=bare_detector()
        detector._confidence=.1;detector._display_confidence=.3;detector._diagnostics=True
        detector._device='cpu';detector._face_detector=None;detector._lock=threading.Lock()
        detector._still_views=still_views
        def box(coords):
            return SimpleNamespace(conf=SimpleNamespace(item=lambda:confidence),cls=SimpleNamespace(item=lambda:1),
                                   xyxy=[SimpleNamespace(tolist=lambda:coords)])
        calls=[]
        def predict(**kwargs):
            calls.append(kwargs)
            w,h=kwargs['source'].size
            # A first find at a fixed place; later finds fill the crop they are given.
            coords=[100,100,300,600] if len(calls)==min(calls_with_box) else [10,10,w-10,h-10]
            boxes=[box(coords)] if len(calls) in calls_with_box else []
            return [SimpleNamespace(boxes=boxes,names={0:'plastic_bottle',1:'metal_can'})]
        detector._model=SimpleNamespace(predict=predict)
        payload=BytesIO();Image.new('RGB',size).save(payload,format='PNG')
        with patch('bcrs_vision.detector_app._detect_faces',return_value=[]):
            return detector.predict(payload.getvalue(),bulk=True,**mode), len(_discovery_views(*size))

    def test_still_scan_without_views_runs_only_the_full_frame(self):
        result,_=self.still_with_box_in({2},.8,still_views=False)  # call 2 would be discovery view 0
        self.assertEqual(result['detections'],[])
        self.assertEqual(result['search_views'],0)

    def test_live_frames_keep_their_one_view_when_still_views_are_off(self):
        result,_=self.still_with_box_in({2},.8,still_views=False,fast=True,search=0)
        self.assertEqual(len(result['detections']),1)

    def test_diagnostics_keep_the_view_that_made_each_candidate(self):
        result,_=self.still_with_box_in({2},.8)  # call 2 is discovery view 0
        candidate=result['diagnostics']['stages']['mapped_candidates'][0]
        self.assertEqual((candidate['search_view'],candidate['focused_view']),(0,True))

    def test_diagnostics_mark_boxes_from_the_native_crop_recheck(self):
        views=len(_discovery_views(1000,700))
        result,_=self.still_with_box_in({2,2+views},.4)  # view 0, then its proposal's recheck
        refined=[d for d in result['diagnostics']['stages']['refined'] if d.get('refined_view')]
        self.assertEqual(len(refined),1)
        self.assertEqual(refined[0]['search_view'],0)

    def test_view_support_counts_distinct_views_that_saw_the_item(self):
        item=[100,100,200,400]
        candidates=[{'bbox_xyxy':item},                                              # full frame
                    {'bbox_xyxy':[105,100,200,400],'focused_view':True,'search_view':3},
                    {'bbox_xyxy':[100,110,200,410],'focused_view':True,'search_view':3},  # same view again
                    {'bbox_xyxy':[100,100,200,390],'focused_view':True,'search_view':3,'refined_view':True},
                    {'bbox_xyxy':[500,100,600,400],'focused_view':True,'search_view':4}]  # elsewhere
        self.assertEqual(_view_support({'bbox_xyxy':item},candidates),3)
        self.assertEqual(_view_support({'bbox_xyxy':[500,100,600,400]},candidates),1)

    def checked_scan(self, **mode):
        """One scan where the model always finds a bottle and the box check calls everything a can."""
        from unittest.mock import patch
        from io import BytesIO
        from PIL import Image
        detector=bare_detector()
        detector._confidence=.1;detector._display_confidence=.3;detector._device='cpu'
        detector._face_detector=None;detector._lock=threading.Lock()
        box=SimpleNamespace(conf=SimpleNamespace(item=lambda:.9),cls=SimpleNamespace(item=lambda:0),
                            xyxy=[SimpleNamespace(tolist=lambda:[100,100,200,400])])
        detector._model=SimpleNamespace(predict=lambda **kw:[SimpleNamespace(boxes=[box],names={0:'plastic_bottle',1:'metal_can'})])
        checked=[]
        class AllCans:
            threshold=.5
            def check(self,image,boxes):
                checked.append(boxes)
                return [{'plastic_bottle':.1,'metal_can':.85,'other':.05} for _ in boxes]
        detector._box_type=AllCans()
        payload=BytesIO();Image.new('RGB',(1000,700)).save(payload,format='PNG')
        with patch('bcrs_vision.detector_app._detect_faces',return_value=[]):
            return detector.predict(payload.getvalue(),**mode),checked

    def test_box_check_relabels_single_item_boxes(self):
        result,checked=self.checked_scan()
        self.assertEqual(checked,[[[100,100,200,400]]])
        found=result['detections'][0]
        self.assertEqual((found['class_name'],found['class_id'],found['detector_class_name']),('metal_can',1,'plastic_bottle'))

    def test_box_check_is_skipped_in_bulk_scans_where_it_mislabels_piles(self):
        for mode in ({'bulk':True},{'bulk':True,'fast':True}):
            result,checked=self.checked_scan(**mode)
            self.assertEqual(checked,[],mode)
            self.assertEqual(result['detections'][0]['class_name'],'plastic_bottle')

    def test_invalid_bulk_resolution_is_rejected_before_loading_model(self):
        with self.assertRaisesRegex(ValueError,'bulk_imgsz'):
            UltralyticsDetector(manifest_weights('container'),bulk_imgsz=1000)

    def test_small_discovery_views_cover_table_and_include_centered_tall_crops(self):
        views=_discovery_views(2037,1147)
        self.assertEqual(views[:2],[(90,(0,0,2037,1147)),(270,(0,0,2037,1147))])
        self.assertIn((0,(1217,200,1733,946)),views)
        self.assertEqual(len(views),48)

    def test_more_confident_end_fragment_does_not_truncate_complete_bottle(self):
        whole={'confidence':.63,'bbox_xyxy':[343,166,2035,645]}
        end={'confidence':.67,'bbox_xyxy':[1070,297,2035,657]}
        self.assertEqual(_deduplicate_container_boxes([end,whole],merge_fragments=True),[whole])

    def test_wide_scene_proposal_cannot_replace_narrow_individual_bottle(self):
        bottle={'confidence':.8,'bbox_xyxy':[600,200,800,850]}
        scene={'confidence':.6,'bbox_xyxy':[0,150,1400,900]}
        self.assertEqual(_deduplicate_container_boxes([bottle,scene],merge_fragments=True),[bottle])

    def test_weaker_box_enclosing_item_and_background_is_dropped(self):
        # Val-split C01-P50-06 and DRIVE-1026-074: crop views wrap a found can
        # plus background, under 3x its area and with an off-centre extent.
        can={'confidence':.86,'bbox_xyxy':[905,388,2139,3920]}
        wrap={'confidence':.85,'bbox_xyxy':[62,365,2143,3935]}
        self.assertEqual(_deduplicate_container_boxes([can,wrap],merge_fragments=True),[can])
        can={'confidence':.87,'bbox_xyxy':[467,86,1408,2290]}
        wrap={'confidence':.54,'bbox_xyxy':[447,94,1907,1916]}
        self.assertEqual(_deduplicate_container_boxes([can,wrap],merge_fragments=True),[can])

    def test_longer_crop_view_extends_box_but_keeps_full_frame_label(self):
        # Val-split C01-P50-05: the full frame labels the bottle correctly but
        # stops short; a rotated whole-image view outlines it fully as a can.
        bottle={'class_id':0,'class_name':'plastic_bottle','confidence':.921,'bbox_xyxy':[994,322,2056,3324]}
        can={'class_id':1,'class_name':'metal_can','confidence':.848,'bbox_xyxy':[980,267,2094,3889],
             'focused_view':True,'search_view':0}
        merged=_deduplicate_container_boxes([bottle,can],merge_fragments=True)
        self.assertEqual(merged,[{**can,'class_id':0,'class_name':'plastic_bottle','confidence':.921}])

    def test_full_frame_label_survives_a_stronger_crop_end_fragment(self):
        base={'class_id':1,'class_name':'metal_can','confidence':.94,'bbox_xyxy':[1000,2000,2000,3600],
              'focused_view':True}
        bottle={'class_id':0,'class_name':'plastic_bottle','confidence':.89,'bbox_xyxy':[990,300,2010,3700]}
        self.assertEqual(_deduplicate_container_boxes([base,bottle],merge_fragments=True),[bottle])

    def test_discovery_edge_margin_rejects_box_just_inside_a_cut_edge(self):
        # Val-split C01-P50-01: a bottom crop sees the bottle base 18 px below its cut.
        tile=(450,2500,3000,4000)
        base=[567,18,1602,1445]
        self.assertTrue(_complete_tile_box(base,tile,3000,4000))
        self.assertFalse(_complete_tile_box(base,tile,3000,4000,margin_fraction=.03))
        self.assertTrue(_complete_tile_box([567,60,1602,1445],tile,3000,4000,margin_fraction=.03))

    def test_sideways_discovery_preserves_full_bottle_and_maps_back_to_source(self):
        from unittest.mock import patch, Mock
        from io import BytesIO
        from PIL import Image
        views=_discovery_views(1412,796)
        view=(270,(490,199,1167,597))
        self.assertIn(view,views)
        # Both orientation families occur early, rather than separate sweeps.
        self.assertTrue(any(angle==0 for angle,_ in views[2:12]))
        self.assertLess(views.index(view),12)
        detector=bare_detector()
        detector._confidence=.1;detector._display_confidence=.3;detector._device='cpu'
        detector._face_detector=None;detector._lock=threading.Lock()
        empty=SimpleNamespace(boxes=[],names={0:'plastic_bottle'})
        box=SimpleNamespace(conf=SimpleNamespace(item=lambda:.384),cls=SimpleNamespace(item=lambda:0),
            xyxy=[SimpleNamespace(tolist=lambda:[91.5,9.5,279.4,632.1])])
        found=SimpleNamespace(boxes=[box],names=empty.names)
        detector._model=SimpleNamespace(predict=Mock(side_effect=[[empty],[found]]))
        payload=BytesIO();Image.new('RGB',(1412,796)).save(payload,format='PNG')
        with patch('bcrs_vision.detector_app._detect_faces',return_value=[]):
            result=detector.predict(payload.getvalue(),fast=True,bulk=True,search=views.index(view))
        self.assertEqual(len(result['detections']),1)
        self.assertEqual(result['detections'][0]['bbox_xyxy'],[499.5,317.6,1122.1,505.5])
        self.assertEqual(result['detections'][0]['search_view'],views.index(view))
        self.assertEqual(detector._model.predict.call_count,2)

    def test_predict_recovers_angled_bottle_before_a_hand_can_win_box_merging(self):
        from unittest.mock import patch
        from io import BytesIO
        from PIL import Image
        def box(coords, confidence):
            return SimpleNamespace(conf=SimpleNamespace(item=lambda: confidence),
                                   cls=SimpleNamespace(item=lambda: 0),
                                   xyxy=[SimpleNamespace(tolist=lambda: coords)])
        detector = bare_detector()
        detector._confidence = .1
        detector._display_confidence = .1
        detector._device = "cpu"
        detector._face_detector = None
        detector._lock = threading.Lock()
        hand = box([895, 112, 1215, 687], .32)
        bottle = box([59, 140, 276, 817], .8)
        results = [SimpleNamespace(boxes=[b], names={0: "plastic_bottle"}) for b in (hand, bottle)]
        from unittest.mock import Mock
        detector._model = SimpleNamespace(predict=Mock(side_effect=[[r] for r in results]))
        analysis = {"barcodes": [], "barcode_regions": [{
            "bbox_xyxy": [773, 350, 896, 460], "corners_xy": [
                [772.8, 392], [803.8, 350.2], [896.2, 418.4], [865.3, 460.3]]}]}
        payload = BytesIO()
        Image.new("RGB", (1340, 755)).save(payload, format="PNG")
        with patch("bcrs_vision.detector_app._analyse_frame", return_value=analysis), \
             patch("bcrs_vision.detector_app._detect_faces", return_value=[[530, 380, 800, 735]]):
            result = detector.predict(payload.getvalue(), fast=True)
        self.assertEqual(detector._model.predict.call_count, 2)
        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["detections"][0]["confidence"], .8)
        self.assertEqual(len(result["detections"][0]["polygon_xy"]), 4)
        self.assertLess(result["detections"][0]["bbox_xyxy"][0], 400)
        self.assertEqual(result["barcodes"], [])

    def test_bulk_native_refinement_keeps_real_score_and_source_coordinates(self):
        from unittest.mock import patch, Mock
        from io import BytesIO
        from PIL import Image
        def box(coords, confidence):
            return SimpleNamespace(conf=SimpleNamespace(item=lambda: confidence),
                cls=SimpleNamespace(item=lambda: 0),
                xyxy=[SimpleNamespace(tolist=lambda: coords)])
        detector = bare_detector()
        detector._confidence = .1
        detector._display_confidence = .1
        detector._device = "cpu"
        detector._face_detector = None
        detector._lock = threading.Lock()
        results = [SimpleNamespace(boxes=[b], names={0: "plastic_bottle"})
                   for b in (box([200, 200, 400, 800], .4), box([20, 40, 225, 660], .9))]
        detector._model = SimpleNamespace(predict=Mock(side_effect=[[r] for r in results]))
        payload = BytesIO()
        Image.new("RGB", (1000, 1000)).save(payload, format="PNG")
        with patch("bcrs_vision.detector_app._discovery_views", return_value=[]), \
             patch("bcrs_vision.detector_app._analyse_frame", return_value={"barcodes": [], "barcode_regions": []}), \
             patch("bcrs_vision.detector_app._detect_faces", return_value=[]):
            result = detector.predict(payload.getvalue(), fast=False, bulk=True)
        self.assertEqual(detector._model.predict.call_count, 2)
        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["detections"][0]["confidence"], .9)
        self.assertEqual(result["detections"][0]["bbox_xyxy"], [196, 204, 401, 824])
        self.assertEqual(detector._model.predict.call_args_list[0].kwargs["imgsz"], 960)
        self.assertEqual(detector._model.predict.call_args_list[1].kwargs["imgsz"], 640)

    def test_quick_bulk_runs_one_detection_pass_without_barcode_work(self):
        from unittest.mock import patch, Mock
        from io import BytesIO
        from PIL import Image
        detector = bare_detector()
        detector._confidence = .1
        detector._display_confidence = .3
        detector._device = "cpu"
        detector._face_detector = None
        detector._lock = threading.Lock()
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: .4),
            cls=SimpleNamespace(item=lambda: 0),
            xyxy=[SimpleNamespace(tolist=lambda: [200, 100, 400, 700])])
        detector._model = SimpleNamespace(predict=Mock(return_value=[
            SimpleNamespace(boxes=[box], names={0: "plastic_bottle"})]))
        payload = BytesIO()
        Image.new("RGB", (1280, 720)).save(payload, format="PNG")
        with patch("bcrs_vision.detector_app._decode_zxing") as decode, \
             patch("bcrs_vision.detector_app._barcode_regions") as regions, \
             patch("bcrs_vision.detector_app._detect_faces", return_value=[]):
            result = detector.predict(payload.getvalue(), fast=True, bulk=True)
        self.assertEqual(detector._model.predict.call_count, 1)
        self.assertEqual(len(result["detections"]), 1)
        decode.assert_not_called()
        regions.assert_not_called()

    def test_focus_hint_recovers_pixels_only_and_cannot_create_a_fake_detection(self):
        from unittest.mock import patch, Mock
        from io import BytesIO
        from PIL import Image
        detector = bare_detector()
        detector._confidence = .1
        detector._display_confidence = .3
        detector._device = "cpu"
        detector._face_detector = None
        detector._lock = threading.Lock()
        empty = SimpleNamespace(boxes=[], names={0: "plastic_bottle"})
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: .7), cls=SimpleNamespace(item=lambda: 0),
            xyxy=[SimpleNamespace(tolist=lambda: [15,30,110,460])])
        found = SimpleNamespace(boxes=[box], names={0: "plastic_bottle"})
        detector._model = SimpleNamespace(predict=Mock(side_effect=[[empty],[found],[empty],[empty]]))
        payload = BytesIO()
        Image.new("RGB", (1000,1000)).save(payload,format="PNG")
        with patch("bcrs_vision.detector_app._detect_faces", return_value=[]):
            result=detector.predict(payload.getvalue(),fast=True,bulk=True,focus=[.2,.1,.3,.55])
            missing=detector.predict(payload.getvalue(),fast=True,bulk=True,focus=[.2,.1,.3,.55])
        self.assertEqual(len(result["detections"]),1)
        self.assertEqual(result["detections"][0]["confidence"],.7)
        self.assertTrue(result["detections"][0]["focused_view"])
        self.assertEqual(missing["detections"],[])

    def test_nested_partial_tile_detection_does_not_count_twice(self):
        whole = {"confidence": .75, "bbox_xyxy": [630, 157, 804, 728]}
        fragment = {"confidence": .68, "bbox_xyxy": [605, 132, 799, 478]}
        neighbour = {"confidence": .8, "bbox_xyxy": [820, 150, 1000, 730]}
        self.assertEqual(_deduplicate_container_boxes(
            [fragment, neighbour, whole], merge_fragments=True), [neighbour, whole])
        # Significant overlap between separate neighbouring bottles is retained.
        a = {"confidence": .9, "bbox_xyxy": [100, 100, 300, 700]}
        b = {"confidence": .8, "bbox_xyxy": [220, 100, 420, 700]}
        self.assertEqual(_deduplicate_container_boxes([a,b], merge_fragments=True), [a,b])

    def test_bulk_merge_preserves_offset_neighbours_even_above_half_iou(self):
        a={'confidence':.9,'bbox_xyxy':[100,100,300,700]}
        b={'confidence':.8,'bbox_xyxy':[160,100,360,700]}
        self.assertEqual(_deduplicate_container_boxes([a,b],merge_fragments=True),[a,b])
        duplicate={'confidence':.7,'bbox_xyxy':[105,105,305,705]}
        self.assertEqual(_deduplicate_container_boxes([a,duplicate],merge_fragments=True),[a])

    def test_containment_cannot_merge_crossing_orientation_boxes(self):
        tall={'confidence':.9,'bbox_xyxy':[100,100,300,700]}
        wide={'confidence':.8,'bbox_xyxy':[90,300,310,450]}
        self.assertEqual(_deduplicate_container_boxes([tall,wide],merge_fragments=True),[tall,wide])

    def test_weak_hand_proposal_cannot_stop_rotation_recovery(self):
        hand = {"bbox_xyxy": [895, 112, 1215, 687], "confidence": .32}
        self.assertTrue(_needs_rotated_view([hand], [], []))
        self.assertFalse(_needs_rotated_view([{**hand, "confidence": .8}], [], []))

    def test_located_bars_reject_hand_edge_and_keep_bottle_without_decoding(self):
        region = {"bbox_xyxy": [773, 350, 896, 460]}
        hand = {"bbox_xyxy": [860, 112, 1215, 687], "confidence": .32}
        bottle = {"bbox_xyxy": [350, 70, 980, 640], "confidence": .38}
        self.assertEqual(_located_barcode_candidates([hand, bottle], [region]), [bottle])
        self.assertEqual(_located_barcode_candidates([hand], [region]), [])
        self.assertEqual(_located_barcode_candidates([hand, bottle], []), [hand, bottle])
        self.assertEqual(_located_barcode_candidates([hand, bottle], [region, region]), [hand, bottle])

    def test_diagonal_barcode_guides_both_bottle_directions_only(self):
        diagonal = {"bbox_xyxy": [770, 350, 900, 460],
                    "corners_xy": [[770, 390], [800, 350], [900, 420], [870, 460]]}
        views = _angled_barcode_views([diagonal], 1340, 755)
        self.assertEqual(len(views), 2)
        self.assertTrue(all(angle == 315 for angle, _ in views))
        self.assertLess(views[0][1][1], views[1][1][1])
        self.assertEqual(_angled_barcode_views([diagonal, diagonal], 1340, 755), [])
        upright = {"corners_xy": [[770, 350], [800, 350], [800, 460], [770, 460]]}
        self.assertEqual(_angled_barcode_views([upright], 1340, 755), [])
        self.assertEqual(_angled_barcode_views([{"bbox_xyxy": diagonal["bbox_xyxy"]}], 1340, 755), [])

    def test_rotated_outline_above_face_is_not_rejected_by_empty_box_corners(self):
        # The axis-aligned envelope crosses a face; the actual rectangle does not.
        from bcrs_vision.mark_preview import unrotate_box
        polygon = _unrotate_polygon([700, 350, 850, 900], 315, 1340, 755)
        bottle = {"bbox_xyxy": unrotate_box([700, 350, 850, 900], 315, 1340, 755),
                  "polygon_xy": polygon, "confidence": .38}
        face = [[580, 420, 800, 730]]
        self.assertEqual(_exclude_face_boxes([bottle], face, []), [bottle])

    def test_batch_tiles_overlap_and_cover_entire_wide_frame(self):
        tiles = _container_tiles(1920, 1080)
        self.assertEqual(tiles, [(0, 0, 1080, 1080), (420, 0, 1500, 1080), (840, 0, 1920, 1080)])
        self.assertEqual(_container_tiles(640, 640), [])
        self.assertEqual(_container_tiles(1080, 1920)[-1], (0, 840, 1080, 1920))

    def test_partial_tile_fragment_cannot_count_as_a_second_container(self):
        tile = (420, 0, 1500, 1080)
        self.assertFalse(_complete_tile_box([0, 50, 220, 900], tile, 1920, 1080))
        self.assertFalse(_complete_tile_box([900, 50, 1080, 900], tile, 1920, 1080))
        self.assertTrue(_complete_tile_box([200, 0, 400, 1080], tile, 1920, 1080))

    def test_one_barcode_cannot_collapse_five_batch_containers_to_one(self):
        from unittest.mock import patch
        from io import BytesIO
        from PIL import Image
        # Keep the image square so this isolates association from tile merging.
        detector = bare_detector()
        detector._confidence = .1
        detector._display_confidence = .3
        detector._device = "cpu"
        detector._face_detector = None
        detector._lock = threading.Lock()
        boxes = [SimpleNamespace(
            conf=SimpleNamespace(item=lambda: .8), cls=SimpleNamespace(item=lambda: 0),
            xyxy=[SimpleNamespace(tolist=lambda i=i: [20+i*240, 20, 160+i*240, 900])],
        ) for i in range(5)]
        detector._model = SimpleNamespace(predict=lambda **kwargs: [
            SimpleNamespace(boxes=boxes, names={0: "plastic_bottle"})])
        payload = BytesIO()
        Image.new("RGB", (1280, 1280)).save(payload, format="PNG")
        analysis = {"barcodes": [{"value": "9336243003951", "bbox_xyxy": [40, 100, 100, 200]}],
                    "barcode_regions": [], "frame_quality": {"usable": True}}
        with patch("bcrs_vision.detector_app._discovery_views", return_value=[]), \
             patch("bcrs_vision.detector_app._analyse_frame", return_value=analysis), \
             patch("bcrs_vision.detector_app._detect_faces", return_value=[]):
            self.assertEqual(len(detector.predict(payload.getvalue())["detections"]), 1)
            self.assertEqual(len(detector.predict(payload.getvalue(), bulk=True)["detections"]), 5)

    def test_located_bars_without_a_valid_number_do_not_become_a_product_read(self):
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        polygon = np.float32([[60, 20], [90, 20], [90, 180], [60, 180]])
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=[]), \
             patch("bcrs_vision.detector_app._barcode_regions", return_value=[polygon]):
            result = _barcode_detail(Image.new("RGB", (300, 240)))
        self.assertEqual(result["barcodes"], [])
        self.assertEqual(result["barcode_regions"], [{"bbox_xyxy": [60, 20, 90, 180]}])

    def test_detail_crop_decoded_number_keeps_original_camera_coordinates(self):
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        polygon = np.float32([[100, 40], [180, 40], [180, 240], [100, 240]])
        read = {"value": "9336243003951", "type": "EAN_13", "bbox_xyxy": [2, 3, 80, 200]}
        with patch("bcrs_vision.detector_app._decode_zxing", side_effect=[[], [read]]), \
             patch("bcrs_vision.detector_app._barcode_regions", return_value=[polygon]):
            result = _barcode_detail(Image.new("RGB", (400, 300)))
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [100, 40, 180, 240])
        self.assertEqual(result["barcodes"][0]["value"], "9336243003951")

    def test_native_region_hint_reads_a_low_contrast_sideways_code(self):
        from unittest.mock import patch
        from PIL import Image
        import numpy as np
        import zxingcpp
        if not hasattr(zxingcpp, "create_barcode"):
            self.skipTest("ZXing writer is unavailable")
        code = zxingcpp.create_barcode("9336243003951", zxingcpp.BarcodeFormat.EAN13)
        pattern = Image.fromarray(np.asarray(zxingcpp.write_barcode_to_image(code, scale=2))).convert("L")
        faint = pattern.point(lambda pixel: round(135 + (pixel - 127) * .25))
        sideways = faint.transpose(Image.Transpose.ROTATE_90).convert("RGB")
        image = Image.new("RGB", (1920, 1080), (240, 240, 240))
        image.paste(sideways, (1100, 400))
        region = [1100, 400, 1100 + sideways.width, 400 + sideways.height]
        # The small-frame locator's hint must also work when the native-size
        # locator returns nothing; the actual ZXing decoder remains in use.
        with patch("bcrs_vision.detector_app._barcode_regions", return_value=[]):
            self.assertEqual(_decode_zxing(image), [])
            result = _barcode_detail(image, region)
        self.assertEqual(result["barcodes"][0]["value"], "9336243003951")
        self.assertEqual(result["barcodes"][0]["type"], "EAN_13")

    def test_distant_barcode_is_read_after_enlarging_the_crop(self):
        from PIL import Image
        import numpy as np
        import zxingcpp
        if not hasattr(zxingcpp, "create_barcode"):
            self.skipTest("ZXing writer is unavailable")
        code = zxingcpp.create_barcode("9336243003951", zxingcpp.BarcodeFormat.EAN13)
        pattern = Image.fromarray(np.asarray(zxingcpp.write_barcode_to_image(code, scale=4))).convert("L")
        # About 1.2 px per bar: too small to read or locate at native size.
        distant = pattern.resize((140, 34), Image.Resampling.BILINEAR).convert("RGB")
        crop = Image.new("RGB", (320, 700), (235, 235, 235))
        crop.paste(distant, (120, 300))
        result = _barcode_detail(crop)
        self.assertEqual(result["barcodes"][0]["value"], "9336243003951")
        x1, y1, x2, y2 = result["barcodes"][0]["bbox_xyxy"]
        # The box is in the crop's own pixels (bars at x 120-260, y 300-334),
        # not the enlarged copy's; the scan strip is widened vertically as usual.
        self.assertTrue(100 <= x1 < x2 <= 280 and 250 <= y1 < 317 < y2 <= 380)

    def test_enlarged_retry_is_only_for_small_distant_crops(self):
        from unittest.mock import patch
        from PIL import Image
        # full-crop read, then each enlarge scale tries two binarizers:
        # under 1000 px 2x and 3x, 1000-2000 px 2x only, 2000 px and up none.
        for size, calls in (((600, 2000), 1), ((600, 1000), 3), ((400, 900), 5)):
            with patch("bcrs_vision.detector_app._decode_zxing", return_value=[]) as decode, \
                 patch("bcrs_vision.detector_app._barcode_regions", return_value=[]):
                _barcode_detail(Image.new("RGB", size))
            self.assertEqual(decode.call_count, calls, size)

    def test_weak_small_bottle_gets_tighter_second_view(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.28),
                              xyxy=[SimpleNamespace(tolist=lambda: [630, 45, 872, 746])])
        crop = _select_refinement_crop([box], [], 1340, 754)
        self.assertLess(crop[0], 630)
        self.assertGreater(crop[2], 872)
        self.assertLess(crop[2] - crop[0], 650)

    def test_face_contaminated_box_uses_bottle_side(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.22),
                              xyxy=[SimpleNamespace(tolist=lambda: [414, 95, 1292, 690])])
        crop = _select_refinement_crop([box], [[600, 250, 850, 650]], 1302, 730)
        self.assertGreater(crop[0], 700)
        self.assertEqual(crop[2], 1302)

    def test_separate_bottle_prevents_wide_face_box_from_being_displayed(self):
        face = [[515, 354, 762, 681]]
        wide = {"confidence": 0.28, "bbox_xyxy": [266, 261, 1019, 754]}
        bottle = {"confidence": 0.16, "bbox_xyxy": [1061, 0, 1340, 754]}
        self.assertEqual(_prefer_face_free_container([wide, bottle], face, []), [bottle])
        self.assertEqual(_prefer_face_free_container([wide], face, []), [wide])

    def test_strong_box_does_not_trigger_another_model_pass(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.85),
                              xyxy=[SimpleNamespace(tolist=lambda: [20, 50, 1200, 550])])
        self.assertIsNone(_select_refinement_crop([box], [], 1302, 730))

    def test_face_rejected_upright_guess_still_triggers_sideways_search(self):
        face_box = {"bbox_xyxy": [308, 175, 849, 720]}
        face = [[536, 407, 806, 749]]
        self.assertTrue(_needs_rotated_view([face_box], face, []))
        self.assertFalse(_needs_rotated_view(
            [{"bbox_xyxy": [200, 150, 350, 650]}], face, [],
        ))

    def test_two_classes_on_same_container_keep_only_stronger_box(self):
        can = {"confidence": 0.23, "bbox_xyxy": [849, 126, 1142, 807]}
        bottle = {"confidence": 0.16, "bbox_xyxy": [845, 118, 1143, 803]}
        separate = {"confidence": 0.35, "bbox_xyxy": [20, 20, 120, 350]}
        self.assertEqual(_deduplicate_container_boxes([bottle, separate, can]), [separate, can])

    def test_partly_offset_boxes_on_one_container_are_collapsed(self):
        left = {"confidence": 0.19, "bbox_xyxy": [560, 150, 900, 870]}
        right = {"confidence": 0.13, "bbox_xyxy": [650, 160, 880, 860]}
        self.assertEqual(_deduplicate_container_boxes([right, left]), [left])

    def test_rotated_tighter_box_wins_over_oversized_face_overlap(self):
        loose = {"confidence": 0.148, "bbox_xyxy": [375, 90, 1187, 651]}
        tight = {"confidence": 0.142, "bbox_xyxy": [361, 255, 1218, 469]}
        self.assertEqual(
            _deduplicate_container_boxes([loose, tight], threshold=0.3, prefer_compact=True),
            [tight],
        )

    def test_unique_barcode_keeps_its_container_and_omits_face_candidate(self):
        bottle = {"confidence": 0.69, "bbox_xyxy": [10, 0, 80, 190]}
        face = {"confidence": 0.40, "bbox_xyxy": [110, 30, 170, 190]}
        barcode = {"value": "8881961176936", "bbox_xyxy": [40, 70, 60, 140]}
        self.assertEqual(_barcode_matched_detections([bottle, face], [barcode]), [bottle])

    def test_ambiguous_or_unlocalized_barcode_keeps_raw_candidates(self):
        detections = [{"confidence": 0.69, "bbox_xyxy": [10, 0, 80, 190]},
                      {"confidence": 0.40, "bbox_xyxy": [110, 30, 170, 190]}]
        one = {"value": "123", "bbox_xyxy": [40, 70, 60, 140]}
        other = {"value": "456", "bbox_xyxy": [45, 80, 55, 100]}
        self.assertEqual(_barcode_matched_detections(detections, [one, other]), detections)
        self.assertEqual(_barcode_matched_detections(detections, []), detections)
        self.assertEqual(_barcode_matched_detections(detections, [{"value": "123"}]), detections)

    def test_face_only_candidate_is_removed_without_barcode(self):
        face_candidate = {"confidence": 0.50, "bbox_xyxy": [20, 10, 120, 190]}
        self.assertEqual(
            _exclude_face_boxes([face_candidate], [[32, 35, 108, 145]], []), []
        )

    def test_bottle_beside_face_and_barcode_matched_bottle_remain(self):
        bottle = {"confidence": 0.65, "bbox_xyxy": [0, 20, 70, 190]}
        face = {"confidence": 0.50, "bbox_xyxy": [100, 10, 190, 190]}
        face_box = [[113, 36, 178, 145]]
        self.assertEqual(_exclude_face_boxes([bottle, face], face_box, []), [bottle])
        barcode = {"value": "123", "bbox_xyxy": [120, 80, 145, 120]}
        self.assertEqual(_exclude_face_boxes([face], face_box, [barcode]), [face])

    def test_head_and_torso_false_box_is_removed_even_when_face_is_small_fraction(self):
        person_shaped_box = {"confidence": 0.50, "bbox_xyxy": [0, 0, 400, 700]}
        actual_bottle = {"confidence": 0.48, "bbox_xyxy": [430, 80, 540, 620]}
        face_box = [[125, 70, 265, 230]]
        self.assertEqual(
            _exclude_face_boxes([person_shaped_box, actual_bottle], face_box, []),
            [actual_bottle],
        )

    def test_horizontal_bottle_held_across_face_is_not_removed(self):
        bottle = {"confidence": 0.15, "bbox_xyxy": [375, 255, 1187, 469]}
        face = [[547, 337, 805, 696]]
        self.assertEqual(_exclude_face_boxes([bottle], face, []), [bottle])

    def test_thin_partial_face_guess_is_removed_even_without_face_center_inside(self):
        guess = {"confidence": 0.2, "bbox_xyxy": [518, 67, 660, 552]}
        face = [[553, 173, 816, 529]]
        self.assertEqual(_exclude_face_boxes([guess], face, []), [])

    def test_face_only_proposal_does_not_trigger_face_side_crop(self):
        box = SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.2),
                              xyxy=[SimpleNamespace(tolist=lambda: [462, 50, 849, 674])])
        self.assertIsNone(_select_refinement_crop([box], [[553, 173, 816, 529]], 1340, 754))

    def test_diagonal_face_and_bottle_box_is_not_accepted_as_tight_horizontal_bottle(self):
        guess = {"confidence": 0.24, "bbox_xyxy": [390, 70, 1295, 655]}
        face = [[552, 155, 825, 525]]
        self.assertEqual(_exclude_face_boxes([guess], face, []), [])

    def test_wide_face_prediction_is_removed_without_bottle(self):
        false_box = {"confidence": 0.35, "bbox_xyxy": [371, 302, 909, 720]}
        face = [[446, 402, 684, 711]]
        self.assertEqual(_exclude_face_boxes([false_box], face, []), [])

    def test_partial_face_overlap_does_not_hide_real_bottle(self):
        bottle = {"confidence": 0.62, "bbox_xyxy": [220, 70, 350, 620]}
        face_box = [[125, 70, 265, 230]]
        self.assertEqual(_exclude_face_boxes([bottle], face_box, []), [bottle])


class DetectorAppTests(unittest.TestCase):
    def setUp(self):
        self.detector = FakeDetector()
        self.catalog = {"9551234567890": {
            "barcode": "9551234567890", "name": "Test can", "volume_ml": 320,
            "container_class": "metal_can", "verification": "photo_checked",
            "evidence_images": ["test-image.jpg"],
        }}
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, max_upload_bytes=1024, product_catalog=self.catalog)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_health_and_detector_page_are_served(self):
        with urlopen(self.base + "/api/health") as response:
            health = json.load(response)
            self.assertEqual(health["model"], "fake.pt")
            self.assertEqual(health["catalog_products"], 1)
            self.assertFalse(health["experimental_condition_available"])
        with urlopen(self.base + "/") as response:
            page = response.read()
            self.assertIn(b"Start live scan", page)
            self.assertIn(b"Your items", page)
            self.assertIn(b"Capture a still", page)
            self.assertIn(b"Each colour is one item", page)
            self.assertIn(b"/figtree.woff2", page)
            self.assertNotIn(b"human-assisted", page)
            self.assertNotIn(b'id="human-review"', page)
            self.assertIn(b"/container-tracks.js", page)
            self.assertIn(b"/verdict.js", page)
            self.assertNotIn(b"Mark model details", page)
            self.assertNotIn(b'id="mark-test"', page)
            self.assertIn(b"Export scan", page)
            self.assertNotIn(b'id="condition-test"', page)
            self.assertNotIn(b"Test a cropped bottle photo", page)
        with urlopen(self.base + "/container-tracks.js") as response:
            self.assertIn(b"ContainerTracks", response.read())
        with urlopen(self.base + "/verdict.js") as response:
            self.assertIn(b"containerVerdict", response.read())
        with urlopen(self.base + "/inspection-report.js") as response:
            self.assertIn(b"buildInspectionReport", response.read())
        with urlopen(self.base + "/live-boxes.js") as response:
            self.assertIn(b"smoothLiveBox", response.read())

    def test_condition_route_is_independent_from_detector_and_opt_in(self):
        from urllib.parse import urlencode
        calls = []
        class Preview:
            supported_classes = ["plastic_bottle", "metal_can"]
            def predict(self, image, regions, classes):
                calls.append((image, regions, classes))
                return {"observations": [{"label": "crushed", "confidence": .9}], "experimental": True}
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.detector, condition_preview=Preview()))
        worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/health") as response:
                self.assertEqual(json.load(response)["experimental_condition_classes"], ["plastic_bottle", "metal_can"])
            query = urlencode({"regions": json.dumps([[.1, .2, .8, .9]]), "classes": json.dumps(["plastic_bottle"])})
            request = Request(f"http://127.0.0.1:{server.server_port}/api/condition?{query}", data=b"test-image", headers={"Content-Type": "image/jpeg"})
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["observations"][0]["label"], "crushed")
            self.assertEqual(calls, [(b"test-image", [[.1, .2, .8, .9]], ["plastic_bottle"])])
            query = urlencode({"regions": json.dumps([[0, 0, 1, 1]]), "classes": json.dumps(["metal_can"])})
            with urlopen(Request(f"http://127.0.0.1:{server.server_port}/api/condition?{query}", data=b"can-image",
                                 headers={"Content-Type": "image/jpeg"})) as response:
                self.assertEqual(json.load(response)["observations"][0]["label"], "crushed")
            self.assertEqual(calls[-1], (b"can-image", [[0, 0, 1, 1]], ["metal_can"]))
        finally:
            server.shutdown(); server.server_close(); worker.join(timeout=2)
        request = Request(self.base + "/api/condition", data=b"test-image", headers={"Content-Type": "image/jpeg"})
        with self.assertRaises(HTTPError) as error: urlopen(request)
        self.assertEqual(error.exception.code, 400)

    def test_closeup_route_absent_without_weights(self):
        with urlopen(self.base + "/api/health") as response:
            self.assertFalse(json.load(response)["experimental_closeup_available"])
        request = Request(self.base + "/api/closeup-type", data=b"test-image", headers={"Content-Type": "image/jpeg"})
        with self.assertRaises(HTTPError) as error: urlopen(request)
        self.assertEqual(error.exception.code, 400)
        with urlopen(self.base + "/closeup-rolling.js") as response:
            self.assertIn(b"rollingCloseupType", response.read())
        with urlopen(self.base + "/") as response:
            self.assertIn(b"/closeup-rolling.js", response.read())

    def test_closeup_route_returns_model_output(self):
        calls = []
        class Closeup:
            def predict(self, image):
                calls.append(image)
                return {"probabilities": {"plastic_bottle": .05, "metal_can": .9, "other": .05},
                        "label": "metal_can", "confidence": .9, "experimental": True}
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.detector, closeup_type=Closeup()))
        worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/api/health") as response:
                self.assertTrue(json.load(response)["experimental_closeup_available"])
            request = Request(base + "/api/closeup-type", data=b"test-image", headers={"Content-Type": "image/jpeg"})
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["label"], "metal_can")
            self.assertEqual(calls, [b"test-image"])
        finally:
            server.shutdown(); server.server_close(); worker.join(timeout=2)

    def test_raw_image_upload_returns_detections(self):
        request = Request(
            self.base + "/api/detect",
            data=b"fake jpeg bytes",
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        self.assertEqual(result["detections"][0]["class_name"], "metal_can")
        self.assertEqual(result["detections"][0]["appearance_hash"], "0123456789abcdef")
        self.assertTrue(result["frame_quality"]["usable"])
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [12, 40, 50, 80])
        self.assertEqual(result["product_matches"][0]["volume_ml"], 320)
        self.assertFalse(result["product_matches"][0]["registry_verified"])
        self.assertEqual(self.detector.last_image, b"fake jpeg bytes")
        self.assertFalse(self.detector.last_fast)

    def test_detail_barcode_scan_does_not_run_container_model(self):
        from io import BytesIO
        from unittest.mock import patch
        from PIL import Image

        payload = BytesIO()
        Image.new("RGB", (80, 40), "white").save(payload, format="JPEG")
        barcode = {"value": "9551234567890", "type": "EAN_13", "bbox_xyxy": [5, 5, 35, 30]}
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=[barcode]):
            request = Request(self.base + "/api/barcode", data=payload.getvalue(),
                              headers={"Content-Type": "image/jpeg"}, method="POST")
            with urlopen(request) as response:
                result = json.load(response)
        self.assertEqual((result["width"], result["height"]), (80, 40))
        self.assertEqual(result["barcodes"], [barcode])
        self.assertIn("blurred", result["frame_quality"]["reasons"])
        self.assertEqual(result["frame_quality"]["brightness"], 255)
        self.assertEqual(result["product_matches"][0]["volume_ml"], 320)
        self.assertFalse(hasattr(self.detector, "last_image"))

    def test_detail_region_is_normalised_and_invalid_regions_are_rejected(self):
        from io import BytesIO
        from unittest.mock import patch
        from PIL import Image
        payload = BytesIO()
        Image.new("RGB", (100, 200), "white").save(payload, format="PNG")
        with patch("bcrs_vision.detector_app._barcode_detail", return_value={"barcodes": []}) as reader:
            request = Request(self.base + "/api/barcode?region=0.2,0.3,0.5,0.8", data=payload.getvalue(),
                              headers={"Content-Type": "image/png"})
            with urlopen(request):
                pass
            self.assertEqual(reader.call_args.args[1], [20, 60, 50, 160])
        for region in ("nan,0,1,1", "0,0,1", "0.8,0,0.2,1", "0,0,2,1"):
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(self.base + "/api/barcode?region=" + region, data=payload.getvalue(),
                                headers={"Content-Type": "image/png"}))
            self.assertEqual(error.exception.code, 400)

    def test_live_request_selects_fast_scan(self):
        request = Request(
            self.base + "/api/detect?mode=live",
            data=b"fake jpeg bytes",
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urlopen(request) as response:
            self.assertEqual(json.load(response)["detections"][0]["class_name"], "metal_can")
        self.assertTrue(self.detector.last_fast)

    def test_live_focus_coordinates_are_validated_and_forwarded(self):
        request = Request(self.base + "/api/detect?mode=live&batch=1&focus=%5B0.1,0.2,0.3,0.9%5D",
                          data=b"fake jpeg bytes",headers={"Content-Type":"image/jpeg"})
        with urlopen(request) as response:
            json.load(response)
        self.assertEqual(self.detector.last_focus,[.1,.2,.3,.9])
        for focus in ("[0,0,2,1]","[0,0,NaN,1]","[true,0,1,1]","[0,0,0,1]"):
            from urllib.parse import quote
            bad=Request(self.base+"/api/detect?mode=live&batch=1&focus="+quote(focus),
                        data=b"fake",headers={"Content-Type":"image/jpeg"})
            with self.assertRaises(HTTPError) as caught:
                urlopen(bad)
            self.assertEqual(caught.exception.code,400)

    def test_bulk_stills_go_to_the_bulk_detector_and_everything_else_stays(self):
        bulk = FakeDetector()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.detector, bulk_detector=bulk))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        def send(query):
            for d in (self.detector, bulk):
                d.last_image = None
            with urlopen(Request(base + "/api/detect" + query, data=b"img", headers={"Content-Type": "image/jpeg"})) as r:
                json.load(r)
            return [name for name, d in (("main", self.detector), ("bulk", bulk)) if d.last_image]
        try:
            self.assertEqual(send("?batch=1"), ["bulk"])
            self.assertTrue(bulk.last_bulk)
            self.assertEqual(send(""), ["main"])
            self.assertEqual(send("?mode=live&batch=1&search=0"), ["main"])
            self.assertEqual(send("?mode=live&batch=1&recover=1"), ["main"])
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=2)

    def test_periodic_live_recovery_uses_the_full_bulk_path(self):
        request = Request(self.base + "/api/detect?mode=live&batch=1&recover=1",
                          data=b"fake jpeg bytes", headers={"Content-Type": "image/jpeg"})
        with urlopen(request) as response:
            json.load(response)
        self.assertTrue(self.detector.last_bulk)
        self.assertFalse(self.detector.last_fast)

    def test_search_view_validation_and_forwarding(self):
        prefix=self.base+'/api/detect?mode=live&batch=1&search='
        with urlopen(Request(prefix+'19',data=b'fake',headers={'Content-Type':'image/jpeg'})):
            pass
        self.assertEqual(self.detector.last_search,19)
        for value in ('-1','256','1.5','nan','0&focus=%5B0,0,1,1%5D'):
            with self.assertRaises(HTTPError) as caught:
                urlopen(Request(prefix+value,data=b'fake',headers={'Content-Type':'image/jpeg'}))
            self.assertEqual(caught.exception.code,400)

    def test_batch_request_selects_multiple_container_path(self):
        request = Request(self.base + "/api/detect?mode=live&batch=1", data=b"fake jpeg bytes",
                          headers={"Content-Type": "image/jpeg"}, method="POST")
        with urlopen(request) as response:
            result = json.load(response)
        self.assertTrue(self.detector.last_bulk)
        self.assertEqual(len(result["detections"]), 1)

    def test_experimental_mark_boxes_are_opt_in_and_do_not_change_checklist_data(self):
        class FakeMarkPreview:
            def __init__(self):
                self.calls = 0

            def predict(self, image_bytes):
                self.calls += 1
                self.image = image_bytes
                return {"marks": [{"bbox_xyxy": [15, 30, 35, 50], "confidence": 0.82}]}

        preview = FakeMarkPreview()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, max_upload_bytes=1024,
                                           mark_preview=preview)
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/health") as response:
                self.assertTrue(json.load(response)["experimental_mark_available"])
            for suffix in ("", "?mode=live&mark_test=1"):
                request = Request(base + "/api/detect" + suffix, data=b"fake jpeg bytes",
                                  headers={"Content-Type": "image/jpeg"}, method="POST")
                with urlopen(request) as response:
                    result = json.load(response)
                self.assertEqual(result["detections"][0]["class_name"], "metal_can")
                self.assertEqual("mark_candidates" in result, bool(suffix))
            self.assertTrue(self.detector.last_fast)
            self.assertEqual(preview.calls, 1)
            self.assertEqual(preview.image, b"fake jpeg bytes")
            self.assertEqual(result["mark_candidates"][0]["confidence"], 0.82)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_mark_request_requires_loaded_preview(self):
        request = Request(self.base + "/api/detect?mark_test=1", data=b"fake jpeg bytes",
                          headers={"Content-Type": "image/jpeg"}, method="POST")
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 400)

    def test_experimental_mark_failure_keeps_container_result(self):
        class FailingMarkPreview:
            def predict(self, _image_bytes):
                raise RuntimeError("model problem")

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.detector, mark_preview=FailingMarkPreview())
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/api/detect?mark_test=1",
                              data=b"fake jpeg bytes", headers={"Content-Type": "image/jpeg"},
                              method="POST")
            with urlopen(request) as response:
                result = json.load(response)
            self.assertEqual(result["detections"][0]["class_name"], "metal_can")
            self.assertEqual(result["mark_candidates"], [])
            self.assertEqual(result["mark_error"], "Experimental mark inference failed")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_mark_preview_endpoint_does_not_run_container_detector(self):
        class FakeMarkPreview:
            def predict(self, image_bytes):
                return {"width": 100, "height": 200, "marks": [
                    {"bbox_xyxy": [15, 30, 35, 50], "confidence": 0.82}
                ]}

        class CountingDetector(FakeDetector):
            calls = 0

            def predict(self, image_bytes, *, fast=False, bulk=False):
                self.calls += 1
                return super().predict(image_bytes, fast=fast)

        detector = CountingDetector()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(detector, mark_preview=FakeMarkPreview())
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/api/mark-preview",
                              data=b"fake jpeg bytes", headers={"Content-Type": "image/jpeg"},
                              method="POST")
            with urlopen(request) as response:
                result = json.load(response)
            self.assertEqual(result["marks"][0]["confidence"], 0.82)
            self.assertEqual(detector.calls, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_average_hash_is_stable_and_compact(self):
        from PIL import Image

        image = Image.new("RGB", (20, 10), color=(80, 120, 160))
        first = _average_hash(image)
        self.assertEqual(first, _average_hash(image.copy()))
        self.assertEqual(len(first), 16)

    def test_zxing_reader_returns_decoded_value_and_image_box(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from PIL import Image

        point = lambda x, y: SimpleNamespace(x=x, y=y)
        position = SimpleNamespace(
            top_left=point(30, 80), top_right=point(30, 20),
            bottom_right=point(10, 20), bottom_left=point(10, 80),
        )
        item = SimpleNamespace(format="EAN-13", valid=True, text="8885022760130", position=position)
        with patch("zxingcpp.read_barcodes", return_value=[item]):
            result = _decode_zxing(Image.new("RGB", (100, 100)))
        self.assertEqual(result, [{
            "value": "8885022760130", "type": "EAN_13",
            "bbox_xyxy": [10, 20, 30, 80],
        }])

    def test_barcode_reader_receives_bgr_pixels(self):
        from unittest.mock import patch

        from PIL import Image

        class FakeBarcodeReader:
            def __init__(self):
                self.pixels = []

            def detectAndDecodeWithType(self, pixels):
                self.pixels.append(pixels[0, 0].tolist())
                return False, (), (), None

        reader = FakeBarcodeReader()
        with patch("cv2.barcode_BarcodeDetector", return_value=reader):
            _analyse_frame(Image.new("RGB", (20, 20), color=(255, 0, 0)))
        self.assertEqual(reader.pixels[0], [0, 0, 255])
        self.assertEqual(len(reader.pixels), 5)

    def test_opencv_box_replaces_matching_zxing_scan_strip(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image

        class FakeBarcodeReader:
            def detectAndDecodeWithType(self, pixels):
                points = np.array([[[10, 20], [70, 20], [70, 80], [10, 80]]], dtype=float)
                return True, ("8885022760130",), ("EAN_13",), points

        zxing = [{"value": "8885022760130", "type": "EAN_13", "bbox_xyxy": [30, 20, 35, 80]}]
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=zxing), \
             patch("cv2.barcode_BarcodeDetector", return_value=FakeBarcodeReader()):
            result = _analyse_frame(Image.new("RGB", (100, 100)), fast=True)
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [10, 20, 70, 80])

    def test_live_scan_skips_expensive_barcode_fallback(self):
        from unittest.mock import patch

        from PIL import Image

        class FakeBarcodeReader:
            calls = 0

            def detectAndDecodeWithType(self, pixels):
                self.calls += 1
                return False, (), (), None

        reader = FakeBarcodeReader()
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=[]), \
             patch("cv2.barcode_BarcodeDetector", return_value=reader):
            _analyse_frame(Image.new("RGB", (100, 100)), fast=True)
        self.assertEqual(reader.calls, 1)

    def test_zxing_only_scan_strip_gets_approximate_barcode_box(self):
        from unittest.mock import patch

        from PIL import Image

        class FakeBarcodeReader:
            def detectAndDecodeWithType(self, pixels):
                return False, (), (), None

        zxing = [{"value": "6979871880520", "type": "EAN_13", "bbox_xyxy": [45, 25, 50, 65]}]
        with patch("bcrs_vision.detector_app._decode_zxing", return_value=zxing), \
             patch("cv2.barcode_BarcodeDetector", return_value=FakeBarcodeReader()):
            result = _analyse_frame(Image.new("RGB", (100, 100)), fast=True)
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [33, 21, 62, 69])

    def test_upscaled_barcode_fallback_restores_original_coordinates(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image

        class FakeBarcodeReader:
            calls = 0

            def detectAndDecodeWithType(self, pixels):
                self.calls += 1
                if self.calls == 1:
                    return False, (), (), None
                self.fallback_shape = pixels.shape
                points = np.array([[[20, 10], [40, 10], [40, 30], [20, 30]]], dtype=float)
                return True, ("8888196176936",), ("EAN_13",), points

        reader = FakeBarcodeReader()
        with patch("cv2.barcode_BarcodeDetector", return_value=reader):
            result = _analyse_frame(Image.new("RGB", (50, 40), color=(255, 0, 0)))
        self.assertEqual(reader.fallback_shape, (80, 100))
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [10, 5, 20, 15])
        self.assertEqual(result["barcodes"][0]["value"], "8888196176936")

    def test_rotated_barcode_fallback_restores_original_coordinates(self):
        from unittest.mock import patch

        import numpy as np
        from PIL import Image

        class FakeBarcodeReader:
            calls = 0

            def detectAndDecodeWithType(self, pixels):
                self.calls += 1
                if self.calls < 4:
                    return False, (), (), None
                points = np.array([[[10, 5], [20, 5], [20, 15], [10, 15]]], dtype=float)
                return True, ("8888196176936",), ("EAN_13",), points

        reader = FakeBarcodeReader()
        with patch("cv2.barcode_BarcodeDetector", return_value=reader):
            result = _analyse_frame(Image.new("RGB", (50, 40), color=(255, 0, 0)))
        self.assertEqual(reader.calls, 4)
        self.assertEqual(result["barcodes"][0]["bbox_xyxy"], [5, 20, 15, 30])

    def test_wrong_content_type_is_rejected(self):
        request = Request(
            self.base + "/api/detect",
            data=b"text",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as context:
            urlopen(request)
        self.assertEqual(context.exception.code, 400)


class DefaultWeightsTest(unittest.TestCase):
    def test_cloud_startup_routes_both_shape_models_through_onnx_with_thread_limit(self):
        from unittest.mock import Mock, patch
        from bcrs_vision.detector_app import main
        bottle = SimpleNamespace(container_class='plastic_bottle')
        can = SimpleNamespace(container_class='metal_can')
        server = Mock(); server.__enter__ = Mock(return_value=server)
        server.__exit__ = Mock(return_value=False)
        server.serve_forever.side_effect = KeyboardInterrupt
        server.server_port = 7860
        with patch('bcrs_vision.detector_app.UltralyticsDetector'), \
             patch('bcrs_vision.detector_app.MarkPreview'), \
             patch('bcrs_vision.condition_preview.ConditionPreview', side_effect=[bottle,can]) as shape, \
             patch('bcrs_vision.onnx_runtime.onnx_weights', side_effect=lambda p:p.with_suffix('.onnx')), \
             patch('bcrs_vision.onnx_runtime.limit_yolo_threads') as limit, \
             patch('torch.set_num_threads'), \
             patch('bcrs_vision.detector_app.make_handler') as handler, \
             patch('bcrs_vision.detector_app.ThreadingHTTPServer', return_value=server) as http:
            self.assertEqual(main(['--device','cpu','--onnx','--threads','2',
                                   '--host','0.0.0.0','--port','7860',
                                   '--can-condition-weights','custom-can.pt']),0)
        self.assertEqual(shape.call_args_list[0].kwargs, {'onnx':True,'threads':2})
        self.assertEqual(shape.call_args_list[1].kwargs,
                         {'onnx':True,'threads':2,'container_class':'metal_can'})
        self.assertEqual(handler.call_args.kwargs['condition_preview'].supported_classes,
                         ['plastic_bottle','metal_can'])
        self.assertEqual(limit.call_count,3)  # container, bulk container, mark
        self.assertEqual(http.call_args.args[0],('0.0.0.0',7860))

    def test_startup_loads_the_box_check_for_single_mode_and_a_viewless_bulk_detector(self):
        from unittest.mock import Mock, patch
        from bcrs_vision.detector_app import main
        server = Mock(); server.__enter__ = Mock(return_value=server)
        server.__exit__ = Mock(return_value=False)
        server.serve_forever.side_effect = KeyboardInterrupt
        server.server_port = 7860
        single, bulk = Mock(name='single'), Mock(name='bulk')
        with patch('bcrs_vision.detector_app.UltralyticsDetector', side_effect=[single, bulk]) as built,              patch('bcrs_vision.detector_app.MarkPreview'),              patch('bcrs_vision.condition_preview.ConditionPreview'),              patch('bcrs_vision.onnx_runtime.onnx_weights', side_effect=lambda p:p.with_suffix('.onnx')),              patch('bcrs_vision.onnx_runtime.limit_yolo_threads') as limit,              patch('torch.set_num_threads'),              patch('bcrs_vision.detector_app.make_handler') as handler,              patch('bcrs_vision.detector_app.ThreadingHTTPServer', return_value=server):
            main(['--device','cpu','--onnx','--threads','2'])
        (single_args, single_kw), (bulk_args, bulk_kw) = built.call_args_list
        self.assertEqual(single_args[0], manifest_weights('container').with_suffix('.onnx'))
        self.assertEqual(single_kw['box_type'], manifest_weights('box_type'))  # PyTorch, no ONNX copy
        self.assertEqual(bulk_args[0], manifest_weights('container_bulk').with_suffix('.onnx'))
        self.assertFalse(bulk_kw['still_views'])
        self.assertIsNone(bulk_kw.get('box_type'))
        self.assertIs(handler.call_args.kwargs['bulk_detector'], bulk)
        self.assertIn(bulk._model, [c.args[0] for c in limit.call_args_list])

    def test_default_weights_come_from_the_runtime_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs" / "runtime-models.json").write_text(json.dumps({"schema_version": 1, "models": [
                {"role": "bcrs_mark", "path": "runs/mark.pt"},
                {"role": "container", "path": "runs/detect/new/weights/best.pt"}]}), encoding="utf-8")
            self.assertEqual(manifest_weights("container", root), root / "runs/detect/new/weights/best.pt")
            self.assertEqual(manifest_weights("bcrs_mark", root), root / "runs/mark.pt")

    def test_repository_manifest_points_at_files_that_exist(self):
        for role in ("container", "container_bulk", "box_type", "bcrs_mark", "bottle_shape_experimental"):
            self.assertTrue(manifest_weights(role).is_file(), role)


class ImageValidationTest(unittest.TestCase):
    def test_undersized_bulk_image_is_rejected_before_planning_search_views(self):
        from io import BytesIO
        from unittest.mock import patch
        from PIL import Image
        buffer = BytesIO(); Image.new("RGB", (10, 10)).save(buffer, format="PNG")
        detector = bare_detector()
        with patch("bcrs_vision.detector_app._discovery_views") as views:
            with self.assertRaisesRegex(ValueError, "at least 16"):
                detector.predict(buffer.getvalue(), bulk=True)
            views.assert_not_called()


if __name__ == "__main__":
    unittest.main()
