const assert = require("node:assert/strict");
const {test} = require("node:test");
const {smoothLiveBox, displayContainerClass, updateContainerType, markBelongsToContainer, barcodeOverlays, detailLabelPosition} = require("../src/bcrs_vision/detector_web/live-boxes.js");

test("one contrary can prediction cannot overturn a tracked bottle, but sustained evidence can", () => {
  let state = {samples: [], type: null};
  const update = (type, score) => state = updateContainerType(state.samples,
    {class_name: type, confidence: score}, state.type);
  for (let i = 0; i < 5; i++) update("plastic_bottle", 0.8);
  update("metal_can", 0.54);
  assert.equal(state.type, "plastic_bottle");
  for (let i = 0; i < 9; i++) update("metal_can", 0.9);
  assert.equal(state.type, "metal_can");
  assert.equal(state.samples.length, 9);
});

test("small frame-to-frame box changes are damped", () => {
  assert.deepEqual(smoothLiveBox([100, 100, 200, 300], [90, 110, 230, 290]),
    [96, 104, 212, 296]);
});

test("a separate or missing object does not inherit the old box", () => {
  assert.deepEqual(smoothLiveBox([100, 100, 200, 300], [400, 100, 500, 300]),
    [400, 100, 500, 300]);
  assert.equal(smoothLiveBox([100, 100, 200, 300], null), null);
});

test("weak can/bottle guesses stay an uncertain container", () => {
  assert.equal(displayContainerClass({class_name: "metal_can", confidence: 0.22}, null), null);
  assert.equal(displayContainerClass({class_name: "plastic_bottle", confidence: 0.15}, null), null);
});

test("a repeated known product barcode fixes the displayed container type", () => {
  const weakCan = {class_name: "metal_can", confidence: 0.22};
  assert.equal(displayContainerClass(weakCan, {container_class: "plastic_bottle"}), "plastic_bottle");
  assert.equal(displayContainerClass({class_name: "metal_can", confidence: 0.8}, null), "metal_can");
});

test("chair-cover mark outside the detected bottle is not shown", () => {
  const container = [{bbox_xyxy: [689, 208, 938, 937]}];
  assert.equal(markBelongsToContainer({bbox_xyxy: [408, 729, 582, 917]}, container), false);
  assert.equal(markBelongsToContainer({bbox_xyxy: [780, 800, 820, 840]}, container), true);
  assert.equal(markBelongsToContainer({bbox_xyxy: [780, 800, 820, 840]}, []), true);
});

test("located bars can be shown without turning into a decoded barcode", () => {
  const region = {bbox_xyxy: [10, 20, 40, 100]};
  assert.deepEqual(barcodeOverlays({barcodes: [], barcode_regions: [region]}), [region]);
  const read = {...region, value: "9336243003951"};
  assert.deepEqual(barcodeOverlays({barcodes: [read], barcode_regions: [region]}), [read]);
});


test("mark label stays outside its outline and avoids an adjacent barcode", () => {
  const mark = [300, 200, 340, 240];
  const barcode = [160, 160, 294, 240];
  const label = detailLabelPosition(mark, [100, 22], [640, 480], [mark, barcode]);
  assert.equal(label.x, 346);
  assert.equal(label.score, 0);
  const second = detailLabelPosition(barcode, [120, 22], [640, 480], [mark, barcode, label.rect]);
  assert.equal(second.score, 0);
});

test("detail labels switch sides at the camera edge", () => {
  const box = [600, 40, 630, 70];
  assert.equal(detailLabelPosition(box, [100, 22], [640, 480], [box]).x, 494);
});

test('cached marks expire and disappear when the container moves or leaves', () => {
  const {recentMarksForFrame} = require('../src/bcrs_vision/detector_web/live-boxes.js');
  const mark = {bbox_xyxy:[750,550,790,590],confidence:.95};
  const detection = {bbox_xyxy:[700,40,950,650]};
  const source = {capturedAt:100, width:1280,height:720,marks:[mark],detections:[detection]};
  const current = {width:1280,height:720,detections:[detection]};
  assert.deepEqual(recentMarksForFrame(source,current,200),[mark]);
  assert.deepEqual(recentMarksForFrame(source,current,701),[]);
  assert.deepEqual(recentMarksForFrame(source,{...current,detections:[]},200),[]);
  assert.deepEqual(recentMarksForFrame(source,{...current,detections:[{bbox_xyxy:[735,40,985,650]}]},200),[]);
  assert.deepEqual(recentMarksForFrame(source,{...current,width:1920},200),[]);
});
