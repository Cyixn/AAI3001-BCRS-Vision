const $ = id => document.getElementById(id);
let stream = null, timer = null, inFlight = false, photoUrl = null, lastBlob = null;

function showMarks(result) {
  const overlay = $("overlay");
  overlay.replaceChildren();
  for (const mark of result.marks) {
    const [x1, y1, x2, y2] = mark.bbox_xyxy;
    const box = document.createElement("div");
    box.className = "box";
    Object.assign(box.style, {left: `${100*x1/result.width}%`, top: `${100*y1/result.height}%`,
      width: `${100*(x2-x1)/result.width}%`, height: `${100*(y2-y1)/result.height}%`});
    const label = document.createElement("span");
    label.textContent = `Possible mark · ${Math.round(mark.confidence*100)}%`;
    box.append(label);
    overlay.append(box);
  }
  $("result").textContent = result.marks.length
    ? `${result.marks.length} possible mark box${result.marks.length===1?"":"es"} · ${result.inference_ms} ms local inference. Check each box yourself.`
    : `No possible mark box in this frame · ${result.inference_ms} ms local inference. A visible mark may still be missed.`;
}

async function inspect(blob) {
  if (inFlight) return;
  inFlight = true;
  try {
    const response = await fetch("/api/mark-preview", {method:"POST",headers:{"Content-Type":blob.type},body:blob});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || `HTTP ${response.status}`);
    lastBlob = blob;
    $("download").disabled = false;
    showMarks(result);
  } catch (error) {
    $("result").textContent = `Test failed: ${error.message}`;
  } finally { inFlight = false; }
}

async function sampleCamera() {
  if (!stream || inFlight || !$("video").videoWidth) return;
  const video = $("video"), canvas = $("canvas");
  const scale = Math.min(1, 1600/video.videoWidth);
  canvas.width = Math.round(video.videoWidth*scale);
  canvas.height = Math.round(video.videoHeight*scale);
  canvas.getContext("2d").drawImage(video,0,0,canvas.width,canvas.height);
  const blob = await new Promise(resolve => canvas.toBlob(resolve,"image/jpeg",0.88));
  if (blob && stream) await inspect(blob);
}

async function stopCamera() {
  if (timer) clearInterval(timer);
  timer = null;
  if (stream) stream.getTracks().forEach(track=>track.stop());
  stream = null;
  $("video").srcObject = null;
  $("camera").disabled = false;
  $("stop").disabled = true;
  $("status").textContent = "Camera stopped. Choose a photo or start it again.";
}

$("camera").addEventListener("click", async () => {
  try {
    await stopCamera();
    stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment",width:{ideal:1920},height:{ideal:1080}},audio:false});
    $("video").srcObject = stream;
    await $("video").play();
    $("video").hidden = false;
    $("photo").hidden = true;
    $("placeholder").hidden = true;
    $("overlay").replaceChildren();
    $("camera").disabled = true;
    $("stop").disabled = false;
    $("status").textContent = "Camera running · testing one frame at a time";
    await sampleCamera();
    timer = setInterval(sampleCamera,500);
  } catch (error) { $("status").textContent = `Camera unavailable: ${error.message}`; }
});
$("stop").addEventListener("click",stopCamera);
$("file").addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  await stopCamera();
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  $("photo").src = photoUrl;
  await $("photo").decode();
  $("photo").hidden = false;
  $("video").hidden = true;
  $("placeholder").hidden = true;
  $("status").textContent = `Testing ${file.name}`;
  await inspect(file);
});
$("download").addEventListener("click", () => {
  if (!lastBlob) return;
  const url = URL.createObjectURL(lastBlob);
  const link = document.createElement("a");
  link.href = url;
  const extension = lastBlob.type === "image/png" ? "png" : lastBlob.type === "image/webp" ? "webp" : "jpg";
  link.download = `bcrs-mark-test-${new Date().toISOString().replaceAll(":","-")}.${extension}`;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});
fetch("/api/health").then(r=>r.json()).then(data=>{
  $("status").textContent = `Local model ready · ${Math.round(data.confidence*100)}% box threshold`;
}).catch(error=>{$("status").textContent=`Could not reach local model: ${error.message}`;});
