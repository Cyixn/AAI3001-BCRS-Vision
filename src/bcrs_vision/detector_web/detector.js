const $ = (id) => document.getElementById(id);
const labels = {plastic_bottle: "Plastic bottle", metal_can: "Metal can"};
let cameraStream = null;
let currentObjectUrl = null;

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

function renderDetections(frame, result) {
  $("count").textContent = result.detections.length;
  $("timing").textContent = `${result.inference_ms.toFixed(1)} ms`;
  const list = $("detections");
  list.replaceChildren();
  if (!result.detections.length) {
    $("message").textContent = "No bottle or can met the confidence threshold. Try a clearer or closer view.";
    return;
  }
  $("message").textContent = `${result.detections.length} container${result.detections.length === 1 ? "" : "s"} detected.`;
  result.detections.forEach((detection, index) => {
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

async function detectBlob(blob, title) {
  if (!blob) return;
  setBusy(true, "Running the detector…");
  $("detections").replaceChildren();
  $("count").textContent = "—";
  $("timing").textContent = "Processing";
  try {
    const frame = await showImage(blob, title);
    const response = await fetch("/api/detect", {
      method: "POST",
      headers: {"Content-Type": blob.type || "image/jpeg"},
      body: blob
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    renderDetections(frame, result);
  } catch (error) {
    $("count").textContent = "0";
    $("timing").textContent = "Failed";
    $("message").textContent = error.message;
  } finally {
    setBusy(false);
  }
}

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}},
      audio: false
    });
    $("camera").srcObject = cameraStream;
    $("camera-panel").hidden = false;
    $("capture-button").hidden = false;
    $("stop-camera-button").hidden = false;
    $("camera-button").hidden = true;
    $("message").textContent = "Camera ready. Hold up a container and capture a frame.";
  } catch (error) {
    $("message").textContent = `Camera unavailable: ${error.message}`;
  }
}

function stopCamera() {
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  $("camera").srcObject = null;
  $("camera-panel").hidden = true;
  $("capture-button").hidden = true;
  $("stop-camera-button").hidden = true;
  $("camera-button").hidden = false;
}

function captureFrame() {
  const video = $("camera");
  if (!video.videoWidth) return;
  const canvas = $("capture-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => detectBlob(blob, "Camera capture"), "image/jpeg", 0.92);
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    if (!response.ok) throw new Error("not ready");
    $("ready-dot").classList.add("ready");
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
$("capture-button").addEventListener("click", captureFrame);
$("stop-camera-button").addEventListener("click", stopCamera);
window.addEventListener("beforeunload", () => { stopCamera(); clearObjectUrl(); });
checkHealth();
