const $ = (id) => document.getElementById(id);
const labels = {plastic_bottle: "Plastic bottle", metal_can: "Metal can"};
let cameraStream = null;
let currentObjectUrl = null;
let liveScanning = false;
let liveTimer = null;
let requestInFlight = false;
let liveSession = 0;
let lastFullResolutionBarcodeAt = 0;
let fullResolutionBarcodeInFlight = false;
let recentFullResolutionBarcode = null;
let barcodeRegionHint = null;
let barcodeReaderError = null;
let modelName = "unknown";
const batchMode = () => $("scan-mode").value === "batch";
let liveBoxes = {container: null, barcode: null, mark: null,
  width: null, height: null};

const freshEvidence = () => ({
  className: null, typeHistory: [], trackedType: null, frames: 0, missed: 0, bestConfidence: 0,
  hashes: [], barcodes: new Set(), barcodeCounts: new Map(), products: new Map(), lastBox: null, lastFrameQuality: null,
  mode: "none", images: 0, markSeenFrames: 0, markBestConfidence: 0, barcodeLocated: false
});
let evidence = freshEvidence();

function stableProduct() {
  if (evidence.barcodes.size !== 1) return null;
  const code = [...evidence.barcodes][0];
  return evidence.products.get(code) || null;
}

function trustedContainerClass(detection, result) {
  if (batchMode()) return displayContainerClass(detection, null);
  const product = stableProduct();
  if (product) return displayContainerClass(detection, product);
  const box = normaliseBox(detection.bbox_xyxy, result.width, result.height);
  return evidence.mode !== "single_image" && intersectionOverUnion(box, evidence.lastBox) >= 0.25
    ? evidence.trackedType : displayContainerClass(detection, null);
}

function setBusy(busy, message = "") {
  $("file-input").disabled = busy;
  $("camera-button").disabled = busy;
  $("capture-button").disabled = busy;
  if (message) $("message").textContent = message;
}

function clearObjectUrl() {
  if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  currentObjectUrl = null;
}

function resetInspection(message = "Ready for one container. Show it to the camera or choose an image.") {
  evidence = freshEvidence();
  recentFullResolutionBarcode = null;
  barcodeRegionHint = null;
  barcodeReaderError = null;
  lastFullResolutionBarcodeAt = 0;
  clearObjectUrl();
  $("image-title").textContent = "No image selected";
  $("image-stage").innerHTML = "<p>Choose an image or start the camera.</p>";
  $("timing").textContent = "—";
  liveBoxes = {container: null, barcode: null, mark: null,
    width: null, height: null};
  $("live-overlay").replaceChildren();
  $("live-overlay").replaceChildren();
  updateChecklist();
  $("message").textContent = message;
  $("detections").replaceChildren();
  $("count").textContent = "0";
  $("frame-quality").textContent = "—";
  setCriterion("mark", "", "Waiting for a mark");
}

function hammingHex(left, right) {
  if (!left || !right || left.length !== right.length) return 64;
  let distance = 0;
  for (let index = 0; index < left.length; index += 1) {
    let value = parseInt(left[index], 16) ^ parseInt(right[index], 16);
    while (value) { distance += value & 1; value >>= 1; }
  }
  return distance;
}

function intersectionOverUnion(left, right) {
  if (!left || !right) return 0;
  const x1 = Math.max(left[0], right[0]);
  const y1 = Math.max(left[1], right[1]);
  const x2 = Math.min(left[2], right[2]);
  const y2 = Math.min(left[3], right[3]);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const leftArea = Math.max(0, left[2] - left[0]) * Math.max(0, left[3] - left[1]);
  const rightArea = Math.max(0, right[2] - right[0]) * Math.max(0, right[3] - right[1]);
  return intersection / Math.max(1, leftArea + rightArea - intersection);
}

const normaliseBox = (box, width, height) =>
  [box[0] / width, box[1] / height, box[2] / width, box[3] / height];

function chooseTrackedDetection(result) {
  if (!result.detections.length) return null;
  if (stableProduct() && result.detections.length === 1) return result.detections[0];
  if (!evidence.className) return result.detections[0];
  const sameClass = result.detections.filter((item) => item.confidence >= 0.5 && item.class_name === evidence.className);
  const nearby = result.detections.filter((item) =>
    intersectionOverUnion(normaliseBox(item.bbox_xyxy, result.width, result.height), evidence.lastBox) >= 0.25);
  const choices = nearby.length ? nearby : sameClass;
  if (!choices.length) return null;
  return choices.sort((a, b) => {
    const aBox = normaliseBox(a.bbox_xyxy, result.width, result.height);
    const bBox = normaliseBox(b.bbox_xyxy, result.width, result.height);
    return intersectionOverUnion(bBox, evidence.lastBox) - intersectionOverUnion(aBox, evidence.lastBox);
  })[0];
}

function accumulateEvidence(result) {
  evidence.images += 1;
  evidence.barcodeLocated = Boolean(result.barcode_regions?.length);
  const detection = chooseTrackedDetection(result);
  const quality = result.frame_quality || {usable: true, reasons: []};
  evidence.lastFrameQuality = quality;
  $("frame-quality").textContent = quality.usable
    ? `Usable · sharpness ${Math.round(quality.blur_score || 0)}`
    : `Ignored · ${(quality.reasons || []).join(", ").replaceAll("_", " ")}`;

  // A valid decoded barcode is evidence even when the bottle model misses a
  // frame. This scanner handles one physical container per inspection.
  if (!result._barcodeEvidenceAlreadyCounted) recordBarcodeEvidence(result);
  const knownProduct = stableProduct();
  if (knownProduct) evidence.className = knownProduct.container_class;

  if (!detection) {
    evidence.missed += 1;
    updateChecklist();
    return null;
  }
  evidence.missed = 0;
  const type = updateContainerType(evidence.typeHistory, detection, evidence.trackedType);
  evidence.typeHistory = type.samples;
  evidence.trackedType = type.type;
  if (!knownProduct) evidence.className = type.type || evidence.className || detection.class_name;
  evidence.lastBox = normaliseBox(detection.bbox_xyxy, result.width, result.height);
  evidence.bestConfidence = Math.max(evidence.bestConfidence, detection.confidence);

  if (quality.usable) {
    evidence.frames += 1;
    const isDistinct = evidence.hashes.every((hash) => hammingHex(hash, detection.appearance_hash) >= 7);
    if (isDistinct) evidence.hashes.push(detection.appearance_hash);
  }
  updateChecklist();
  return detection;
}

function recordBarcodeEvidence(result) {
  const seenThisFrame = new Set((result.barcodes || []).filter((barcode) => barcode.value)
    .map((barcode) => `${barcode.type}: ${barcode.value}`));
  for (const code of seenThisFrame) {
    evidence.barcodeCounts.set(code, (evidence.barcodeCounts.get(code) || 0) + 1);
  }
  evidence.barcodes = stableBarcodes(evidence.barcodeCounts, evidence.mode);
  for (const product of result.product_matches || []) {
    evidence.products.set(`${product.barcode_type}: ${product.barcode}`, product);
  }
}

function setCriterion(name, state, detail) {
  const item = document.querySelector(`[data-criterion="${name}"]`);
  if (!item) return;
  item.classList.remove("pass", "progress", "fail");
  if (state) item.classList.add(state);
  item.querySelector(".criterion-icon").textContent = state === "pass" ? "✓" : state === "fail" ? "×" : state === "progress" ? "◔" : "○";
  item.querySelector("small").textContent = detail;
  updateSummary();
}

// Neutral summary of the visible checks. It counts evidence only and never
// states eligibility: the reverse vending machine makes that decision.
function updateSummary() {
  const rows = [...document.querySelectorAll("[data-criterion]")].filter((row) => !row.hidden);
  const stateOf = (row) => ["pass", "fail", "progress"].find((name) => row.classList.contains(name)) || "";
  const passed = rows.filter((row) => stateOf(row) === "pass").length;
  const failed = rows.filter((row) => stateOf(row) === "fail").length;
  const title = evidence.images || evidence.frames
    ? `${passed} of ${rows.length} camera checks passed${failed ? `, ${failed} failed` : ""}`
    : "No checks yet";
  $("summary-title").textContent = title;
  $("summary-meter").ariaLabel = title;
  document.querySelectorAll("[data-meter]").forEach((bar) => {
    const row = document.querySelector(`[data-criterion="${bar.dataset.meter}"]`);
    bar.hidden = !row || row.hidden;
    bar.className = row ? stateOf(row) : "";
  });
}

function syncModeNav() {
  const mode = $("scan-mode").value;
  document.querySelectorAll("[data-mode]").forEach((button) => {
    if (button.dataset.mode === mode) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("screen-title").textContent = mode === "batch" ? "Count a batch" : "Check one container";
}

function updateChecklist() {
  $("checklist").hidden = batchMode();
  $("batch-results").hidden = !batchMode();
  const assessment = assessInspection(evidence);
  const singleImage = evidence.mode === "single_image";
  $("reset-button").hidden = evidence.images === 0;
  $("report-button").disabled = batchMode() || !evidence.className && !evidence.barcodes.size;
  $("coverage").textContent = singleImage ? `${evidence.images} image${evidence.images === 1 ? "" : "s"}` :
    evidence.images ? "Live scan" : "Ready to scan";
  document.querySelector('[data-criterion="container"] strong').textContent = singleImage ? "Container detected" : evidence.missed ? "Container seen earlier" : "Container tracked";
  const containerReady = singleImage ? Boolean(evidence.className) : evidence.frames >= 3;
  const containerLabel = stableProduct()
    ? labels[evidence.className] || evidence.className
    : evidence.bestConfidence >= 0.5
      ? labels[evidence.className] || evidence.className
      : "Container (type uncertain)";
  setCriterion("container", containerReady ? "pass" : evidence.frames ? "progress" : "",
    evidence.className
      ? singleImage
        ? `${containerLabel} · ${Math.round(evidence.bestConfidence * 100)}% detector box score in this image`
        : `${containerLabel} · ${Math.min(evidence.frames, 3)}/3 tracking frames · ${Math.round(evidence.bestConfidence * 100)}% best box score${evidence.missed ? " · no matching container in the current frame" : ""}`
      : singleImage && evidence.images ? "No bottle or can detected in this image" : "Waiting for a bottle or can");
  const codes = [...evidence.barcodes];
  setCriterion("barcode", codes.length === 1 ? "pass" : codes.length > 1 || evidence.frames || (singleImage && evidence.images) ? "progress" : "",
    codes.length > 1 ? `Conflicting repeated reads: ${codes.join(" · ")}. Start next container and scan one at a time.`
      : codes.length ? `${codes[0]}${singleImage ? "" : " · repeated read"}` : singleImage && evidence.images
        ? "No barcode decoded from this image; visible bars alone do not confirm a readable code"
        : barcodeReaderError ? barcodeReaderError
          : evidence.barcodeCounts.size ? "Barcode decoded; checking for a repeat read"
          : evidence.barcodeLocated ? "Bars located, but the number has not been decoded"
            : "Searching with the barcode reader");
  const product = assessment.product;
  const classConflict = assessment.classConflict;
  const volumeReady = assessment.volume !== null && assessment.volume >= 150 && assessment.volume <= 3000;
  const volumeItem = document.querySelector('[data-criterion="volume"]');
  volumeItem.classList.toggle("blocked", false);
  setCriterion("volume", volumeReady ? "pass" : assessment.volume !== null ? "fail" : "",
    codes.length > 1 ? "Multiple barcodes: volume cannot be linked to one container"
      : product ? `${product.volume_ml} ml · ${product.name} · team-photo record${classConflict ? " · container class needs review" : ""}`
          : "Waiting for a decoded barcode number to look up the volume");

}

function downloadInspectionReport() {
  if (!evidence.className && !evidence.barcodes.size) return;
  const timestamp = new Date().toISOString();
  const report = buildInspectionReport(evidence, modelName, timestamp);
  const blob = new Blob([`${JSON.stringify(report, null, 2)}\n`], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `bcrs-inspection-${timestamp.replaceAll(":", "-")}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function showImage(blob, title) {
  clearObjectUrl();
  currentObjectUrl = URL.createObjectURL(blob);
  const frame = document.createElement("div");
  frame.className = "image-frame";
  const image = document.createElement("img");
  image.alt = title;
  image.src = currentObjectUrl;
  frame.append(image);
  $("image-stage").replaceChildren(frame);
  $("image-title").textContent = title;
  await image.decode();
  return frame;
}

function addBox(frame, detection, result, index) {
  const [x1, y1, x2, y2] = detection.bbox_xyxy;
  const box = document.createElement("div");
  const displayClass = trustedContainerClass(detection, result);
  box.className = `box ${displayClass ? `class-${displayClass === "metal_can" ? 1 : 0}` : "class-unknown"}`;
  box.style.left = `${100 * x1 / result.width}%`;
  box.style.top = `${100 * y1 / result.height}%`;
  box.style.width = `${100 * (x2 - x1) / result.width}%`;
  box.style.height = `${100 * (y2 - y1) / result.height}%`;
  const tag = document.createElement("span");
  const kind = displayClass === "plastic_bottle" ? "Bottle" :
    displayClass === "metal_can" ? "Can" : "Container";
  tag.textContent = `${batchMode() ? `${index + 1} · ` : ""}${kind} · ${Math.round(detection.confidence * 100)}%`;
  if (!batchMode() && stableProduct()) box.setAttribute("aria-label", `${kind} from barcode; ${Math.round(detection.confidence * 100)}% detector box score`);
  box.append(tag);
  frame.append(box);
}

function addBarcodeBox(frame, barcode, result) {
  if (!barcode.bbox_xyxy) return;
  const [x1, y1, x2, y2] = barcode.bbox_xyxy;
  if (![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 || y2 <= y1) return;
  const box = document.createElement("div");
  box.className = `box barcode-box${barcode.value ? "" : " barcode-reading"}${x2 > result.width * 0.7 ? " label-left" : ""}`;
  box.style.left = `${100 * x1 / result.width}%`;
  box.style.top = `${100 * y1 / result.height}%`;
  box.style.width = `${100 * (x2 - x1) / result.width}%`;
  box.style.height = `${100 * (y2 - y1) / result.height}%`;
  const tag = document.createElement("span");
  tag.textContent = barcode.value ? "Barcode" : "Barcode · reading";
  box.append(tag);
  frame.append(box);
}

function addMarkBox(frame, mark, result) {
  const [x1, y1, x2, y2] = mark.bbox_xyxy;
  if (![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 || y2 <= y1) return;
  const box = document.createElement("div");
  box.className = `box mark-box${x2 > result.width * 0.7 ? " label-left" : ""}`;
  box.style.left = `${100 * x1 / result.width}%`;
  box.style.top = `${100 * y1 / result.height}%`;
  box.style.width = `${100 * (x2 - x1) / result.width}%`;
  box.style.height = `${100 * (y2 - y1) / result.height}%`;
  box.setAttribute("aria-label", `BCRS mark · ${Math.round(mark.confidence * 100)}% model confidence`);
  const tag = document.createElement("span");
  tag.textContent = `BCRS · ${Math.round(mark.confidence * 100)}%`;
  box.append(tag);
  frame.append(box);
}

function renderMarkCandidates(result) {
  if (!$("mark-test").checked) {
    setCriterion("mark", "", "Mark scanning paused");
    return;
  }
  if (result.mark_error) {
    setCriterion("mark", "progress", result.mark_error);
    return;
  }
  if (result.mark_preview_pending) {
    setCriterion("mark", evidence.markSeenFrames ? "pass" : "progress", evidence.markSeenFrames
      ? `Checking this view · candidate seen earlier (best ${Math.round(evidence.markBestConfidence * 100)}%)`
      : "Checking this view for a mark…");
    return;
  }
  const count = Math.min(1, (result.mark_candidates || []).length);
  const frameLabel = result.mark_preview_recent ? "in a recent frame" : "in this frame";
  setCriterion("mark", count || evidence.markSeenFrames ? "pass" : "progress", count
    ? `Detected ${frameLabel} · ${Math.round((result.mark_candidates[0]?.confidence || 0) * 100)}% model confidence`
    : evidence.markSeenFrames
      ? `No box ${frameLabel}; seen in ${evidence.markSeenFrames} earlier frame${evidence.markSeenFrames === 1 ? "" : "s"} (best ${Math.round(evidence.markBestConfidence * 100)}%)`
      : `Searching for a BCRS mark`);
}

function recordMarkCandidates(marks) {
  if (!marks?.length) return;
  evidence.markSeenFrames += 1;
  evidence.markBestConfidence = Math.max(evidence.markBestConfidence, marks[0].confidence);
}

function renderResultCards(result) {
  $("count").textContent = result.detections.length;
  if (batchMode()) {
    $("coverage").textContent = "Batch count";
    $("batch-count").textContent = `${result.detections.length} container${result.detections.length === 1 ? "" : "s"} detected`;
    $("batch-detail").textContent = `${result.barcodes?.length || 0} barcode numbers read · ${result.mark_candidates?.length || 0} mark boxes in this frame`;
  }
  $("timing").textContent = result.frame_ms
    ? `${Math.round(result.frame_ms)} ms/frame`
    : `${result.inference_ms.toFixed(1)} ms model`;
  const list = $("detections");
  list.replaceChildren();
  result.detections.forEach((detection, index) => {
    const card = document.createElement("article");
    card.className = "detection";
    const number = document.createElement("span");
    const displayClass = trustedContainerClass(detection, result);
    number.className = `number ${displayClass ? `class-${displayClass === "metal_can" ? 1 : 0}` : "class-unknown"}`;
    number.textContent = index + 1;
    const text = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = displayClass
      ? labels[displayClass] || displayClass.replaceAll("_", " ")
      : "Container · type uncertain";
    const confidence = document.createElement("small");
    confidence.textContent = !batchMode() && stableProduct()
      ? `Type from decoded product barcode · ${Math.round(detection.confidence * 100)}% detector box score`
      : !batchMode() && evidence.typeHistory.length > 1 && displayClass === evidence.trackedType
        ? `Type from recent views · ${Math.round(detection.confidence * 100)}% detector box score`
      : `${(detection.confidence * 100).toFixed(1)}% detector score`;
    text.append(name, confidence);
    card.append(number, text);
    list.append(card);
  });
}

function positionDetailLabels(frame) {
  const bounds = frame.getBoundingClientRect();
  const boxes = [...frame.querySelectorAll(".barcode-box, .mark-box")];
  const rectangles = boxes.map((box) => {
    const r = box.getBoundingClientRect();
    return [r.left - bounds.left, r.top - bounds.top, r.right - bounds.left, r.bottom - bounds.top];
  });
  const occupied = [...rectangles];
  boxes.forEach((box, index) => {
    const tag = box.querySelector("span");
    const r = tag.getBoundingClientRect();
    const position = detailLabelPosition(rectangles[index], [r.width, r.height],
      [bounds.width, bounds.height], occupied);
    tag.style.right = "auto";
    tag.style.left = `${position.x - rectangles[index][0]}px`;
    tag.style.top = `${position.y - rectangles[index][1]}px`;
    occupied.push(position.rect);
  });
}

function renderStatic(frame, result) {
  result.detections.forEach((detection, index) => addBox(frame, detection, result, index));
  barcodeOverlays(result).forEach((barcode) => addBarcodeBox(frame, barcode, result));
  if ($("mark-test").checked) (result.mark_candidates || []).slice(0, batchMode() ? undefined : 1).forEach((mark) => addMarkBox(frame, mark, result));
  positionDetailLabels(frame);
  renderResultCards(result);
  renderMarkCandidates(result);
}

function renderLive(result, freshFrame = false) {
  if (liveBoxes.width !== result.width || liveBoxes.height !== result.height) {
    liveBoxes = {container: null, barcode: null, mark: null,
      width: result.width, height: result.height};
  }
  if (freshFrame) {
    liveBoxes.container = result.detections.length
      ? smoothLiveBox(liveBoxes.container, result.detections[0].bbox_xyxy) : null;
    const barcode = barcodeOverlays(result).find((item) => item.bbox_xyxy);
    liveBoxes.barcode = barcode
      ? smoothLiveBox(liveBoxes.barcode, barcode.bbox_xyxy) : null;
    liveBoxes.mark = result.mark_candidates?.length
      ? smoothLiveBox(liveBoxes.mark, result.mark_candidates[0].bbox_xyxy) : null;
  }
  const withMarks = $("mark-test").checked
    ? {...result, mark_candidates: batchMode() ? result.mark_candidates || [] : liveBoxes.mark && result.mark_candidates?.length
      ? [{...result.mark_candidates[0], bbox_xyxy: liveBoxes.mark}] : []}
    : {...result, mark_candidates: []};
  const overlay = $("live-overlay");
  overlay.replaceChildren();
  withMarks.detections.forEach((detection, index) => addBox(overlay,
    !batchMode() && index === 0 && liveBoxes.container
      ? {...detection, bbox_xyxy: liveBoxes.container} : detection, withMarks, index));
  barcodeOverlays(withMarks).forEach((barcode, index) => addBarcodeBox(overlay,
    !batchMode() && index === 0 && liveBoxes.barcode
      ? {...barcode, bbox_xyxy: liveBoxes.barcode} : barcode, withMarks));
  (withMarks.mark_candidates || []).slice(0, batchMode() ? undefined : 1).forEach((mark) => addMarkBox(overlay, mark, withMarks));
  positionDetailLabels(overlay);
  renderResultCards(withMarks);
  renderMarkCandidates(withMarks);
}

async function sendFrame(blob, fast = false) {
  const options = new URLSearchParams();
  if (fast) options.set("mode", "live");
  if (batchMode()) options.set("batch", "1");
  if (!fast && $("mark-test").checked) options.set("mark_test", "1");
  const url = `/api/detect${options.size ? `?${options}` : ""}`;
  const response = await fetch(url, {
    method: "POST", headers: {"Content-Type": blob.type || "image/jpeg"}, body: blob
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

async function sendMarkFrame(blob) {
  const response = await fetch("/api/mark-preview", {
    method: "POST", headers: {"Content-Type": blob.type || "image/jpeg"}, body: blob
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

async function sendBarcodeFrame(blob, hint = null) {
  const options = new URLSearchParams();
  if (hint) options.set("region", hint.join(","));
  const response = await fetch(`/api/barcode${options.size ? `?${options}` : ""}`, {
    method: "POST", headers: {"Content-Type": blob.type || "image/jpeg"}, body: blob
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

async function detectBlob(blob, title, preserveEvidence = false) {
  if (!blob) return;
  if (!preserveEvidence) stopLiveScan();
  if (!preserveEvidence || evidence.mode === "single_image") resetInspection("Running the detector…");
  const inspectionSession = liveSession;
  evidence.mode = preserveEvidence ? "camera_session" : "single_image";
  setBusy(true);
  $("timing").textContent = "Processing";
  try {
    const frame = await showImage(blob, title);
    const [result, detail] = await Promise.all([sendFrame(blob), sendBarcodeFrame(blob).catch((error) => {
      if (inspectionSession === liveSession) barcodeReaderError = `Barcode reader unavailable: ${error.message}`;
      return {barcodes: []};
    })]);
    if (inspectionSession !== liveSession) return;
    if (!result.barcodes?.length && detail.barcodes?.length) {
      result.barcodes = detail.barcodes;
      result.product_matches = detail.product_matches;
    }
    result.mark_candidates = (result.mark_candidates || []).filter((mark) =>
      markBelongsToContainer(mark, result.detections));
    if (!batchMode()) {
      accumulateEvidence(result);
      recordMarkCandidates(result.mark_candidates);
    }
    renderStatic(frame, result);
    $("message").textContent = batchMode()
      ? "Batch counted in this image. Barcode numbers are listed only when decoded."
      : result.detections.length
      ? preserveEvidence ? "High-resolution frame added to this inspection." : "Single image inspected."
      : result.barcodes?.length
        ? "Barcode decoded; no bottle or can met the detector threshold. Keep this one container in view."
        : "No bottle or barcode was detected in this frame. Try a closer, steadier view.";
  } catch (error) {
    $("timing").textContent = "Failed";
    $("message").textContent = error.message;
  } finally {
    setBusy(false);
  }
}

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}, width: {ideal: 1920}, height: {ideal: 1080}},
      audio: false
    });
    $("camera").srcObject = cameraStream;
    $("camera-panel").hidden = false;
    $("scan-button").hidden = false;
    $("capture-button").hidden = false;
    $("stop-camera-button").hidden = false;
    $("camera-button").hidden = true;
    $("message").textContent = "Camera ready. Start live scan and rotate one container slowly.";
  } catch (error) {
    $("message").textContent = `Camera unavailable: ${error.message}`;
  }
}

function stopLiveScan() {
  liveScanning = false;
  liveSession += 1;
  recentFullResolutionBarcode = null;
  liveBoxes = {container: null, barcode: null, mark: null,
    width: null, height: null};
  $("live-overlay").replaceChildren();
  clearTimeout(liveTimer);
  liveTimer = null;
  $("scan-button").textContent = "Start live scan";
  $("live-dot").classList.remove("ready");
  $("live-status-text").textContent = "Camera ready";
}

function stopCamera() {
  stopLiveScan();
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  $("camera").srcObject = null;
  $("camera-panel").hidden = true;
  $("scan-button").hidden = true;
  $("capture-button").hidden = true;
  $("stop-camera-button").hidden = true;
  $("camera-button").hidden = false;
}

function frameBlob(fullResolution = false) {
  return new Promise((resolve) => {
    const video = $("camera");
    if (!video.videoWidth) { resolve(null); return; }
    // Each capture owns its canvas; a full-resolution barcode request can run
    // alongside the smaller detector frame without changing its pixels.
    const canvas = document.createElement("canvas");
    const scale = fullResolution || batchMode() ? 1 : Math.min(1, 1280 / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(resolve, "image/jpeg", fullResolution ? 0.95 : 0.84);
  });
}

async function scanFullResolutionBarcode(session) {
  if (fullResolutionBarcodeInFlight) return;
  fullResolutionBarcodeInFlight = true;
  try {
    const blob = await frameBlob(true);
    if (!blob || !liveScanning || session !== liveSession) return;
    const hint = barcodeRegionHint && performance.now() - barcodeRegionHint.receivedAt < 1500
      ? barcodeRegionHint.box : null;
    const result = await sendBarcodeFrame(blob, hint);
    if (!liveScanning || session !== liveSession) return;
    barcodeReaderError = null;
    // Count the independent native-pixel read now. Overlay freshness and slow
    // model responses must not discard a valid number or delay volume lookup.
    if (!batchMode()) {
      recordBarcodeEvidence(result);
      const product = stableProduct();
      if (product) evidence.className = product.container_class;
      updateChecklist();
    }
    recentFullResolutionBarcode = {...result, receivedAt: performance.now(), counted: !batchMode()};
  } catch (error) {
    if (liveScanning && session === liveSession) {
      barcodeReaderError = `Barcode reader unavailable: ${error.message}`;
      updateChecklist();
    }
  } finally {
    fullResolutionBarcodeInFlight = false;
  }
}

function addRecentFullResolutionBarcode(result) {
  const recent = recentFullResolutionBarcode;
  if (result.barcodes?.length || !recent || performance.now() - recent.receivedAt > 650) return;
  const sx = result.width / recent.width;
  const sy = result.height / recent.height;
  result.barcodes = recent.barcodes.map((item) => ({...item,
    bbox_xyxy: item.bbox_xyxy?.map((value, index) => value * (index % 2 ? sy : sx))}));
  result.barcode_regions = (recent.barcode_regions || []).map((item) => ({...item,
    bbox_xyxy: item.bbox_xyxy.map((value, index) => value * (index % 2 ? sy : sx))}));
  result.product_matches = recent.product_matches || [];
  result._barcodeEvidenceAlreadyCounted = recent.counted;
  recent.counted = true;
}

async function liveStep() {
  if (!liveScanning || requestInFlight) return;
  requestInFlight = true;
  const session = liveSession;
  const started = performance.now();
  try {
    const blob = await frameBlob();
    if (!blob) return;
    if (performance.now() - lastFullResolutionBarcodeAt >= 900) {
      lastFullResolutionBarcodeAt = performance.now();
      void scanFullResolutionBarcode(session);
    }
    const markPromise = $("mark-test").checked
      ? sendMarkFrame(blob).catch((error) => ({marks: [], mark_error: `Mark scan: ${error.message}`}))
      : Promise.resolve({marks: []});
    const [result, markResult] = await Promise.all([sendFrame(blob, true), markPromise]);
    if (!liveScanning || session !== liveSession) return;
    const region = barcodeOverlays(result)[0]?.bbox_xyxy;
    if (region && !batchMode()) barcodeRegionHint = {
      box: normaliseBox(region, result.width, result.height), receivedAt: performance.now()
    };
    addRecentFullResolutionBarcode(result);
    result.mark_candidates = $("mark-test").checked
      ? (markResult.marks || []).filter((mark) => markBelongsToContainer(mark, result.detections))
      : [];
    if (markResult.mark_error) result.mark_error = markResult.mark_error;
    result.frame_ms = performance.now() - started;
    if (!batchMode()) {
      accumulateEvidence(result);
      recordMarkCandidates(result.mark_candidates);
    }
    renderLive(result, true);
    $("live-status-text").textContent = `Camera live · boxes ~${Math.round(1000 / result.frame_ms)} updates/s`;
    $("message").textContent = batchMode()
      ? "Counting the containers visible in this frame. Space them apart so their outlines do not overlap."
      : result.detections.length
      ? "Tracking one container. Rotate it slowly to collect new views."
      : result.barcodes?.length
        ? "Barcode decoded. Bottle or can not detected in this frame; evidence was retained."
        : evidence.frames || evidence.barcodes.size
          ? "Container temporarily out of view; evidence retained. Reset before showing a different container."
          : "Searching for a bottle, can, or readable barcode…";
  } catch (error) {
    $("message").textContent = `Live scan error: ${error.message}`;
    stopLiveScan();
  } finally {
    requestInFlight = false;
    if (liveScanning) liveTimer = setTimeout(liveStep, 0);
  }
}

function toggleLiveScan() {
  if (liveScanning) { stopLiveScan(); return; }
  if (evidence.mode === "single_image" || !evidence.frames && !evidence.barcodes.size) {
    resetInspection("Live scan started. Keep one container in view.");
  }
  evidence.mode = "live";
  liveScanning = true;
  liveSession += 1;
  $("scan-button").textContent = "Pause live scan";
  $("live-dot").classList.add("ready");
  $("live-status-text").textContent = "Scanning continuously";
  liveStep();
}

async function captureOnce() {
  const resume = liveScanning;
  stopLiveScan();
  const session = liveSession;
  try {
    const blob = await frameBlob(true);
    if (blob && session === liveSession) await detectBlob(blob, "Camera capture", true);
  } finally {
    // Respect a stop/reset made while the still was being processed.
    if (resume && session === liveSession && cameraStream) toggleLiveScan();
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    if (!response.ok) throw new Error("not ready");
    $("ready-dot").classList.add("ready");
    modelName = health.model;
    $("model-status").textContent = `${health.model} ready`;
    $("mark-test").disabled = !health.experimental_mark_available;
    $("mark-test").checked = Boolean(health.experimental_mark_available);
    $("mark-test-results").hidden = !health.experimental_mark_available;
    if (!health.experimental_mark_available) {
      $("mark-test").title = "Start the scanner with --mark-weights to test candidate boxes";
    }
    updateSummary();
  } catch {
    $("model-status").textContent = "Detector unavailable";
  }
}

$("file-input").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) detectBlob(file, file.name);
  event.target.value = "";
});
$("scan-mode").addEventListener("change", () => {
  stopLiveScan();
  resetInspection(batchMode() ? "Show the group, then start scanning to count containers." : "Ready to scan one container.");
  syncModeNav();
  $("session-note").textContent = batchMode()
    ? "Show the whole group to the camera. Batch count shows the containers in view; switch to One container for a barcode number and product volume."
    : "Hold one can or bottle up to the camera and turn it slowly so the barcode faces you. Use Start next container when you switch to another one.";
});
document.querySelectorAll("[data-mode]").forEach((button) => button.addEventListener("click", () => {
  if ($("scan-mode").value === button.dataset.mode) return;
  $("scan-mode").value = button.dataset.mode;
  $("scan-mode").dispatchEvent(new Event("change"));
}));
$("camera-button").addEventListener("click", startCamera);
$("scan-button").addEventListener("click", toggleLiveScan);
$("capture-button").addEventListener("click", captureOnce);
$("stop-camera-button").addEventListener("click", stopCamera);
$("reset-button").addEventListener("click", () => {
  stopLiveScan();
  resetInspection("Ready for the next container. Show it alone, then start live scan.");
});
$("report-button").addEventListener("click", downloadInspectionReport);
$("mark-test").addEventListener("change", () => {
  liveBoxes.mark = null;
  if (!$("mark-test").checked) {
    document.querySelectorAll(".mark-box").forEach((box) => box.remove());
  }
  setCriterion("mark", "", $("mark-test").checked ? "Checking the next frame" : "Mark scanning paused");
});
window.addEventListener("beforeunload", () => { stopCamera(); clearObjectUrl(); });
resetInspection("Detections will appear here.");
checkHealth();
