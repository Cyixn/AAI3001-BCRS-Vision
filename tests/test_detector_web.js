const assert = require('node:assert/strict');
const {test} = require('node:test');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function scanner() {
  const items = new Map();
  const element = (id) => {
    if (!items.has(id)) {
      const classes = new Set();
      const children = new Map();
      items.set(id, {value: id === 'scan-mode' ? 'single' : '', checked: true,
        textContent: '', hidden: false, disabled: false, style: {},
        classList: {add: x => classes.add(x), remove: (...xs) => xs.forEach(x => classes.delete(x)),
          toggle: (x, on) => on ? classes.add(x) : classes.delete(x), contains: x => classes.has(x)},
        replaceChildren() {}, addEventListener() {}, querySelector(selector) {
          if (!children.has(selector)) children.set(selector, {textContent: ''});
          return children.get(selector);
        }});
    }
    return items.get(id);
  };
  let now = 0;
  const context = vm.createContext({document: {getElementById: element,
      querySelector: element, querySelectorAll: () => []},
    window: {addEventListener() {}}, performance: {now: () => now},
    URL: {revokeObjectURL() {}}, setTimeout: () => 1, clearTimeout() {}, URLSearchParams});
  for (const name of ['inspection-report.js', 'live-boxes.js', 'detector.js']) {
    let source = fs.readFileSync(path.join(__dirname, '../src/bcrs_vision/detector_web', name), 'utf8');
    if (name === 'detector.js') source = source.replace('resetInspection("Detections will appear here.");\ncheckHealth();', '');
    vm.runInContext(source, context);
  }
  return {run: code => vm.runInContext(code, context), element, advance: ms => now += ms};
}

const read = {width: 1920, height: 1080, barcodes: [
  {value: '9336243003951', type: 'EAN_13', bbox_xyxy: [100, 200, 150, 400]}],
  product_matches: [{barcode: '9336243003951', barcode_type: 'EAN_13',
    name: 'Rokeby', volume_ml: 425, container_class: 'plastic_bottle'}]};

test('two independent native reads update barcode and volume without a model response', async () => {
  const s = scanner();
  s.run(`liveScanning = true; liveSession = 1; evidence.mode = 'live';
    frameBlob = async () => ({type: 'image/jpeg'});
    sendBarcodeFrame = async () => (${JSON.stringify(read)});`);
  await s.run('scanFullResolutionBarcode(1)');
  assert.equal(s.element('[data-criterion="barcode"]').classList.contains('pass'), false);
  await s.run('scanFullResolutionBarcode(1)');
  assert.equal(s.element('[data-criterion="barcode"]').classList.contains('pass'), true);
  assert.equal(s.element('[data-criterion="volume"]').classList.contains('pass'), true);
  s.advance(2000);
  s.run('addRecentFullResolutionBarcode({width:1280,height:720,barcodes:[]})');
  assert.equal(s.run('evidence.barcodeCounts.get("EAN_13: 9336243003951")'), 2);
  assert.equal(s.run('stableProduct().volume_ml'), 425);
});

test('fresh detail overlays do not count the same response twice', async () => {
  const s = scanner();
  s.run(`liveScanning = true; liveSession = 1; evidence.mode = 'live';
    frameBlob = async () => ({}); sendBarcodeFrame = async () => (${JSON.stringify(read)});`);
  await s.run('scanFullResolutionBarcode(1)');
  s.run(`const modelResult = {width:1280,height:720,barcodes:[],detections:[]};
    addRecentFullResolutionBarcode(modelResult); accumulateEvidence(modelResult);`);
  assert.equal(s.run('evidence.barcodeCounts.get("EAN_13: 9336243003951")'), 1);
});

test('a detail response from before reset cannot affect the next container', async () => {
  const s = scanner();
  s.run(`liveScanning = true; liveSession = 1; evidence.mode = 'live';
    frameBlob = async () => ({}); sendBarcodeFrame = async () => {
      liveSession += 1; return (${JSON.stringify(read)});
    };`);
  await s.run('scanFullResolutionBarcode(1)');
  assert.equal(s.run('evidence.barcodeCounts.size'), 0);
});

test('a still capture resumes an active scanner after processing', async () => {
  const s = scanner();
  s.run(`liveScanning = true; cameraStream = {}; evidence.mode = 'live';
    frameBlob = async () => ({}); detectBlob = async () => {};
    liveStep = () => {};`);
  await s.run('captureOnce()');
  assert.equal(s.run('liveScanning'), true);
  assert.equal(s.element('scan-button').textContent, 'Pause live scan');
});

test('a stop made during a still capture takes precedence over resuming', async () => {
  const s = scanner();
  s.run(`liveScanning = true; cameraStream = {}; frameBlob = async () => ({});
    detectBlob = async () => {stopLiveScan();}; liveStep = () => {};`);
  await s.run('captureOnce()');
  assert.equal(s.run('liveScanning'), false);
});

test('BCRS detection uses the same checklist states and retains earlier evidence', () => {
  const s = scanner();
  s.run('recordMarkCandidates([{confidence:.95}]); renderMarkCandidates({mark_candidates:[{confidence:.95}]});');
  const row = s.element('[data-criterion="mark"]');
  assert.equal(row.classList.contains('pass'), true);
  assert.match(row.querySelector('small').textContent, /Detected in this frame.*95%/);
  s.run('renderMarkCandidates({mark_candidates:[]})');
  assert.equal(row.classList.contains('pass'), true);
  assert.match(row.querySelector('small').textContent, /earlier frame/);
  s.run('resetInspection()');
  assert.equal(row.classList.contains('pass'), false);
});

test('reset during still processing discards its old detections and barcode', async () => {
  const s = scanner();
  s.run(`showImage = async () => ({});
    sendFrame = async () => {stopLiveScan(); resetInspection();
      return {width:100,height:100,detections:[],barcodes:[]};};
    sendBarcodeFrame = async () => (${JSON.stringify(read)});`);
  await s.run('detectBlob({}, "Camera capture", true)');
  assert.equal(s.run('evidence.barcodeCounts.size'), 0);
  assert.equal(s.run('evidence.images'), 0);
});
