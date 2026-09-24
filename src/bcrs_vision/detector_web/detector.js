const $ = (id) => document.getElementById(id);
const labels = {plastic_bottle: "Plastic bottle", metal_can: "Metal can"};
let cameraStream = null;
let currentObjectUrl = null;
let liveScanning = false;
let liveTimer = null;
let requestInFlight = false;
let modelName = "unknown";

const freshEvidence = () => ({
  className: null, frames: 0, missed: 0, bestConfidence: 0,
  hashes: [], barcodes: new Set(), lastBox: null, lastFrameQuality: null
});
let evidence = freshEvidence();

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

function resetInspection(message = "Inspection reset. Show one container to begin.") {
  evidence = freshEvidence();
  $("live-overlay").replaceChildren();
  updateChecklist();
  $("message").textContent = message;
  $("detections").replaceChildren();
  $("count").textContent = "0";
  $("frame-quality").textContent = "—";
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
  if (!evidence.className) return result.detections[0];
  const sameClass = result.detections.filter((item) => item.class_name === evidence.className);
  if (!sameClass.length) return null;
  return sameClass.sort((a, b) => {
    const aBox = normaliseBox(a.bbox_xyxy, result.width, result.height);
    const bBox = normaliseBox(b.bbox_xyxy, result.width, result.height);
    return intersectionOverUnion(bBox, evidence.lastBox) - intersectionOverUnion(aBox, evidence.lastBox);
  })[0];
}

function accumulateEvidence(result) {
  const detection = chooseTrackedDetection(result);
  const quality = result.frame_quality || {usable: true, reasons: []};
  evidence.lastFrameQuality = quality;
  $("frame-quality").textContent = quality.usable
    ? `Usable · sharpness ${Math.round(quality.blur_score || 0)}`
    : `Ignored · ${(quality.reasons || []).join(", ").replaceAll("_", " ")}`;

  // A valid decoded barcode is evidence even when the bottle model misses a
  // frame. This scanner handles one physical container per inspection.
  for (const barcode of result.barcodes || []) {
    if (barcode.value) evidence.barcodes.add(`${barcode.type}: ${barcode.value}`);
  }

  if (!detection) {
    evidence.missed += 1;
    updateChecklist();
    return null;
  }
  evidence.missed = 0;
  if (!evidence.className) evidence.className = detection.class_name;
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

function setCriterion(name, state, detail) {
  const item = document.querySelector(`[data-criterion="${name}"]`);
  if (!item) return;
  item.classList.remove("pass", "progress");
  if (state) item.classList.add(state);
  item.querySelector(".criterion-icon").textContent = state === "pass" ? "✓" : state === "progress" ? "◔" : "○";
  item.querySelector("small").textContent = detail;
}

function updateChecklist() {
  $("report-button").disabled = !evidence.frames && !evidence.barcodes.size;
  $("coverage").textContent = `${evidence.hashes.length} views`;
  const containerReady = evidence.frames >= 3;
  setCriterion("container", containerReady ? "pass" : evidence.frames ? "progress" : "",
    evidence.className
      ? `${labels[evidence.className] || evidence.className} · ${evidence.frames}/3 stable frames · ${Math.round(evidence.bestConfidence * 100)}% best confidence${evidence.missed ? " · temporarily out of view" : ""}`
      : "Waiting for a stable bottle or can");
  setCriterion("views", evidence.hashes.length ? "progress" : "",
    `${evidence.hashes.length} varying frame${evidence.hashes.length === 1 ? "" : "s"} captured · rotation and full coverage unverified`);
  const codes = [...evidence.barcodes];
  setCriterion("barcode", codes.length === 1 ? "pass" : codes.length > 1 || evidence.frames ? "progress" : "",
    codes.length > 1 ? `Multiple barcodes decoded (${codes.length}); check that only one container was shown and reset if not.`
      : codes.length ? codes[0] : "Searching with the barcode reader");

  const outcome = $("outcome");
  if (!containerReady) {
    outcome.className = "outcome";
    outcome.innerHTML = "<strong>More evidence required</strong><span>Keep one container clearly in view.</span>";
  } else if (codes.length > 1) {
    outcome.className = "outcome pending";
    outcome.innerHTML = "<strong>Check the scanned container</strong><span>More than one barcode was decoded. Reset and scan one physical container at a time.</span>";
  } else {
    outcome.className = "outcome pending";
    outcome.innerHTML = "<strong>Container inspection in progress</strong><span>Deposit Mark, empty-state and damage models are still required before refund readiness can be assessed.</span>";
  }
}

function downloadInspectionReport() {
  if (!evidence.frames && !evidence.barcodes.size) return;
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
  box.className = `box class-${detection.class_id}`;
  box.style.left = `${100 * x1 / result.width}%`;
  box.style.top = `${100 * y1 / result.height}%`;
  box.style.width = `${100 * (x2 - x1) / result.width}%`;
  box.style.height = `${100 * (y2 - y1) / result.height}%`;
  const tag = document.createElement("span");
  tag.textContent = `${index + 1} · ${Math.round(detection.confidence * 100)}%`;
  box.append(tag);
  frame.append(box);
}

function addBarcodeBox(frame, barcode, result) {
  if (!barcode.value || !barcode.bbox_xyxy) return;
  const [x1, y1, x2, y2] = barcode.bbox_xyxy;
  if (![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 || y2 <= y1) return;
  const box = document.createElement("div");
  box.className = "box barcode-box";
  box.style.left = `${100 * x1 / result.width}%`;
  box.style.top = `${100 * y1 / result.height}%`;
  box.style.width = `${100 * (x2 - x1) / result.width}%`;
  box.style.height = `${100 * (y2 - y1) / result.height}%`;
  const tag = document.createElement("span");
  tag.textContent = `Barcode decoded${barcode.type ? ` · ${barcode.type}` : ""}`;
  box.append(tag);
  frame.append(box);
}

function renderResultCards(result) {
  $("count").textContent = result.detections.length;
  $("timing").textContent = `${result.inference_ms.toFixed(1)} ms`;
  const list = $("detections");
  list.replaceChildren();
  result.detections.forEach((detection, index) => {
    const card = document.createElement("article");
    card.className = "detection";
    const number = document.createElement("span");
    number.className = `number class-${detection.class_id}`;
    number.textContent = index + 1;
    const text = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = labels[detection.class_name] || detection.class_name.replaceAll("_", " ");
    const confidence = document.createElement("small");
    confidence.textContent = `${(detection.confidence * 100).toFixed(1)}% confidence`;
    text.append(name, confidence);
    card.append(number, text);
    list.append(card);
  });
}

function renderStatic(frame, result) {
  result.detections.forEach((detection, index) => addBox(frame, detection, result, index));
  (result.barcodes || []).forEach((barcode) => addBarcodeBox(frame, barcode, result));
  renderResultCards(result);
}

function renderLive(result) {
  const overlay = $("live-overlay");
  overlay.replaceChildren();
  result.detections.forEach((detection, index) => addBox(overlay, detection, result, index));
  (result.barcodes || []).forEach((barcode) => addBarcodeBox(overlay, barcode, result));
  renderResultCards(result);
}

async function sendFrame(blob) {
  const response = await fetch("/api/detect", {
    method: "POST", headers: {"Content-Type": blob.type || "image/jpeg"}, body: blob
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

async function detectBlob(blob, title, preserveEvidence = false) {
  if (!blob) return;
  if (!preserveEvidence) resetInspection("Running the detector…");
  setBusy(true);
  $("timing").textContent = "Processing";
  try {
    const frame = await showImage(blob, title);
    const result = await sendFrame(blob);
    accumulateEvidence(result);
    renderStatic(frame, result);
    $("message").textContent = result.detections.length
      ? "Single frame inspected."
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
    const canvas = $("capture-canvas");
    const scale = fullResolution ? 1 : Math.min(1, 1280 / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(resolve, "image/jpeg", fullResolution ? 0.95 : 0.84);
  });
}

async function liveStep() {
  if (!liveScanning || requestInFlight) return;
  requestInFlight = true;
  try {
    const blob = await frameBlob();
    if (!blob) return;
    const result = await sendFrame(blob);
    accumulateEvidence(result);
    renderLive(result);
    $("message").textContent = result.detections.length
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
    if (liveScanning) liveTimer = setTimeout(liveStep, 180);
  }
}

function toggleLiveScan() {
  if (liveScanning) { stopLiveScan(); return; }
  if (!evidence.frames && !evidence.barcodes.size) resetInspection("Live scan started. Keep one container in view.");
  liveScanning = true;
  $("scan-button").textContent = "Pause live scan";
  $("live-dot").classList.add("ready");
  $("live-status-text").textContent = "Scanning continuously";
  liveStep();
}

async function captureOnce() {
  stopLiveScan();
  const blob = await frameBlob(true);
  if (blob) detectBlob(blob, "Camera capture", true);
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    if (!response.ok) throw new Error("not ready");
    $("ready-dot").classList.add("ready");
    modelName = health.model;
    $("model-status").textContent = `${health.model} ready`;
  } catch {
    $("model-status").textContent = "Detector unavailable";
  }
}

$("file-input").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) detectBlob(file, file.name);
  event.target.value = "";
});
$("camera-button").addEventListener("click", startCamera);
$("scan-button").addEventListener("click", toggleLiveScan);
$("capture-button").addEventListener("click", captureOnce);
$("stop-camera-button").addEventListener("click", stopCamera);
$("reset-button").addEventListener("click", () => resetInspection());
$("report-button").addEventListener("click", downloadInspectionReport);
window.addEventListener("beforeunload", () => { stopCamera(); clearObjectUrl(); });
resetInspection("Detections will appear here.");
checkHealth();
