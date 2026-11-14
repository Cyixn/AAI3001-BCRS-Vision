"use strict";
const $ = (id) => document.getElementById(id);
const SHORT = { plastic_bottle: "bottle", metal_can: "can", hand: "hand" };
const MIN_SIDE = 4; // image pixels
let records = [], rec = null, boxes = [], sel = -1, dirty = false, history = [];
let newClass = "plastic_bottle", drag = null;

const frame = $("frame"), photo = $("photo");
const scale = () => photo.clientWidth / rec.width;
const copy = (list) => list.map((b) => ({ ...b, bbox_xyxy: [...b.bbox_xyxy] }));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

async function load() {
  const response = await fetch("/api/records");
  records = (await response.json()).records;
  renderQueue();
  const first = records.find((r) => r.status === "draft") || records[0];
  if (first) open(first.id);
}

function renderQueue() {
  const filter = $("filter").value, queue = $("queue");
  queue.replaceChildren();
  for (const split of ["test", "train"]) {
    const items = records.filter((r) => r.split === split && (filter === "all" || r.status === filter));
    if (!items.length) continue;
    const h = document.createElement("h3");
    h.textContent = split === "test" ? "TEST SET" : "TRAIN";
    queue.append(h);
    for (const r of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = rec && rec.id === r.id ? "active" : "";
      b.innerHTML = `<span><strong></strong><small></small></span><span class="pill ${r.status}">${r.status === "draft" ? "to check" : r.status}</span>`;
      b.querySelector("strong").textContent = r.name;
      b.querySelector("small").textContent = `${r.boxes.length} box${r.boxes.length === 1 ? "" : "es"}`;
      b.onclick = () => open(r.id);
      queue.append(b);
    }
  }
  const count = (split) => {
    const all = records.filter((r) => r.split === split);
    return `${all.filter((r) => r.status !== "draft").length}/${all.length}`;
  };
  $("progress").textContent = `Test ${count("test")} done · Train ${count("train")} done`;
}

function open(id) {
  if (dirty && !confirm("This photo has unsaved changes. Leave without saving?")) return;
  rec = records.find((r) => r.id === id);
  boxes = copy(rec.boxes); sel = -1; dirty = false; history = [];
  $("split-name").textContent = rec.split === "test" ? "TEST SET PHOTO" : "TRAIN PHOTO";
  $("filename").textContent = rec.name;
  $("status").textContent = rec.status === "draft" ? "Draft, not checked" : rec.status === "checked" ? "Checked" : "Skipped";
  $("note").value = rec.note || "";
  $("toolbar").hidden = false; $("editor").hidden = false;
  $("hint").textContent = "Drag on the photo to add a box. Click a box to select it; drag it to move, drag a corner to resize.";
  $("message").textContent = ""; $("message").className = "";
  frame.querySelectorAll(".bx").forEach((el) => el.remove());
  photo.removeAttribute("src");
  photo.onload = render;
  photo.src = `/images/${rec.id}`;
  renderQueue();
}

function render() {
  if (!rec || !photo.clientWidth) return;
  const s = scale();
  frame.querySelectorAll(".bx").forEach((el) => el.remove());
  boxes.forEach((b, i) => {
    const [x1, y1, x2, y2] = b.bbox_xyxy;
    const el = document.createElement("div");
    el.className = `bx ${SHORT[b.class_name]}${b.guessed ? " guessed" : ""}${i === sel ? " sel" : ""}`;
    el.dataset.index = i;
    Object.assign(el.style, { left: `${x1 * s}px`, top: `${y1 * s}px`, width: `${(x2 - x1) * s}px`, height: `${(y2 - y1) * s}px` });
    el.innerHTML = `<span>${i + 1} ${SHORT[b.class_name]}${b.guessed ? "?" : ""}</span>` +
      ["nw", "ne", "sw", "se"].map((c) => `<i class="h ${c}" data-corner="${c}"></i>`).join("");
    frame.append(el);
  });
  renderList();
  document.querySelectorAll(".cls").forEach((b) => {
    const active = sel >= 0 ? boxes[sel].class_name : newClass;
    b.classList.toggle("on", b.dataset.class === active);
  });
  $("status").textContent = dirty ? "Unsaved changes" :
    rec.status === "draft" ? "Draft, not checked" : rec.status === "checked" ? "Checked" : "Skipped";
}

function renderList() {
  const list = $("box-list");
  list.replaceChildren();
  $("box-count").textContent = `${boxes.length} box${boxes.length === 1 ? "" : "es"} · ` +
    `${boxes.filter((b) => b.class_name === "plastic_bottle").length} bottles, ${boxes.filter((b) => b.class_name === "metal_can").length} cans, ${boxes.filter((b) => b.class_name === "hand").length} hands`;
  boxes.forEach((b, i) => {
    const li = document.createElement("li");
    li.className = i === sel ? "sel" : "";
    li.innerHTML = `<b>${i + 1}</b><select aria-label="Class of box ${i + 1}"><option value="plastic_bottle">Bottle</option><option value="metal_can">Can</option><option value="hand">Hand</option></select>${b.guessed ? "<em>GUESS</em>" : ""}<button type="button" aria-label="Delete box ${i + 1}">✕</button>`;
    const select = li.querySelector("select");
    select.value = b.class_name;
    select.onchange = () => { setClass(i, select.value); };
    li.querySelector("button").onclick = (e) => { e.stopPropagation(); remove(i); };
    li.onclick = (e) => { if (e.target.tagName !== "SELECT") { sel = i; render(); } };
    list.append(li);
  });
}

function change() { history.push(copy(boxes)); if (history.length > 100) history.shift(); }
function changed() { dirty = true; render(); }

function setClass(i, name) {
  if (i < 0) { newClass = name; render(); return; }
  change();
  boxes[i].class_name = name; boxes[i].guessed = false; newClass = name;
  changed();
}

function remove(i) {
  if (i < 0) return;
  change();
  boxes.splice(i, 1);
  sel = Math.min(sel, boxes.length - 1);
  if (sel === i) sel = -1;
  changed();
}

function undo() {
  if (!history.length) return;
  boxes = history.pop(); sel = -1; changed();
}

function point(event) {
  const r = photo.getBoundingClientRect(), s = scale();
  return [clamp((event.clientX - r.left) / s, 0, rec.width), clamp((event.clientY - r.top) / s, 0, rec.height)];
}

frame.addEventListener("pointerdown", (event) => {
  if (!rec || event.button !== 0) return;
  event.preventDefault();
  const p = point(event), boxEl = event.target.closest(".bx");
  frame.setPointerCapture(event.pointerId);
  if (boxEl) {
    const i = Number(boxEl.dataset.index);
    sel = i;
    drag = { mode: event.target.dataset.corner || "move", start: p, orig: [...boxes[i].bbox_xyxy], before: copy(boxes), moved: false };
    render();
  } else {
    sel = -1;
    drag = { mode: "draw", start: p };
    render();
  }
});

frame.addEventListener("pointermove", (event) => {
  if (!drag) return;
  const p = point(event), [sx, sy] = drag.start;
  if (drag.mode === "draw") {
    const s = scale(), d = $("draw");
    Object.assign(d.style, { left: `${Math.min(sx, p[0]) * s}px`, top: `${Math.min(sy, p[1]) * s}px`,
      width: `${Math.abs(p[0] - sx) * s}px`, height: `${Math.abs(p[1] - sy) * s}px` });
    d.hidden = false;
    return;
  }
  let [x1, y1, x2, y2] = drag.orig;
  const dx = p[0] - sx, dy = p[1] - sy;
  if (drag.mode === "move") {
    const w = x2 - x1, h = y2 - y1;
    x1 = clamp(x1 + dx, 0, rec.width - w); y1 = clamp(y1 + dy, 0, rec.height - h);
    x2 = x1 + w; y2 = y1 + h;
  } else {
    if (drag.mode.includes("w")) x1 = Math.min(p[0], x2 - MIN_SIDE); else x2 = Math.max(p[0], x1 + MIN_SIDE);
    if (drag.mode.includes("n")) y1 = Math.min(p[1], y2 - MIN_SIDE); else y2 = Math.max(p[1], y1 + MIN_SIDE);
  }
  boxes[sel].bbox_xyxy = [x1, y1, x2, y2];
  drag.moved = drag.moved || Math.abs(dx) + Math.abs(dy) > 0.5;
  render();
});

frame.addEventListener("pointerup", (event) => {
  if (!drag) return;
  const p = point(event), [sx, sy] = drag.start;
  if (drag.mode === "draw") {
    $("draw").hidden = true;
    if (Math.abs(p[0] - sx) >= MIN_SIDE && Math.abs(p[1] - sy) >= MIN_SIDE) {
      change();
      boxes.push({ class_name: newClass, guessed: false,
        bbox_xyxy: [Math.min(sx, p[0]), Math.min(sy, p[1]), Math.max(sx, p[0]), Math.max(sy, p[1])] });
      sel = boxes.length - 1;
      changed();
    }
  } else if (drag.moved) {
    history.push(drag.before);
    changed();
  }
  drag = null;
});

async function submit(status) {
  const body = { id: rec.id, status, note: $("note").value,
    boxes: boxes.map((b) => ({ class_name: b.class_name, bbox_xyxy: b.bbox_xyxy.map((v) => Math.round(v * 10) / 10) })) };
  $("save").disabled = $("skip").disabled = true;
  try {
    const response = await fetch("/api/review", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!response.ok) throw new Error((await response.text()).match(/<p>Message: (.*?)\.?<\/p>/)?.[1] || response.statusText);
    const saved = await response.json();
    Object.assign(rec, saved);
    dirty = false;
    const order = records.filter((r) => r.split === "test").concat(records.filter((r) => r.split === "train"));
    const next = order.slice(order.indexOf(rec) + 1).find((r) => r.status === "draft") || order.find((r) => r.status === "draft");
    if (next) open(next.id); else { renderQueue(); render(); }
    $("message").className = "";
    $("message").textContent = `Saved ${saved.name} (${status === "skip" ? "skipped" : `${saved.boxes.length} boxes`}).`;
  } catch (error) {
    $("message").className = "error";
    $("message").textContent = `Not saved: ${error.message}`;
  } finally {
    $("save").disabled = $("skip").disabled = false;
  }
}

$("save").onclick = () => submit("checked");
$("skip").onclick = () => { if (confirm("Leave this photo out of the dataset?")) submit("skip"); };
$("filter").onchange = renderQueue;
$("delete-box").onclick = () => remove(sel);
$("undo").onclick = undo;
document.querySelectorAll(".cls").forEach((b) => { b.onclick = () => setClass(sel, b.dataset.class); });
$("toggle-boxes").onclick = () => {
  frame.classList.toggle("frame-hidden");
  $("toggle-boxes").firstChild.textContent = frame.classList.contains("frame-hidden") ? "Show boxes " : "Hide boxes ";
};
$("zoom").onchange = () => {
  const z = Number($("zoom").value);
  frame.classList.toggle("zoomed", z > 1);
  photo.style.height = z > 1 ? `${Math.round(window.innerHeight * 0.68 * z)}px` : "";
  render();
};
$("note").oninput = () => { if (!dirty) { dirty = true; render(); } };
window.addEventListener("resize", render);
window.addEventListener("beforeunload", (e) => { if (dirty) e.preventDefault(); });

document.addEventListener("keydown", (event) => {
  if (!rec || ["TEXTAREA", "SELECT", "INPUT"].includes(document.activeElement.tagName)) return;
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && key === "z") { event.preventDefault(); undo(); }
  else if (event.ctrlKey || event.metaKey || event.altKey) return;
  else if (key === "b") setClass(sel, "plastic_bottle");
  else if (key === "c") setClass(sel, "metal_can");
  else if (key === "h") setClass(sel, "hand");
  else if (key === "delete" || key === "backspace") { event.preventDefault(); remove(sel); }
  else if (key === "escape") { sel = -1; render(); }
  else if (key === "v") $("toggle-boxes").click();
  else if (key === "tab" && boxes.length) { event.preventDefault(); sel = (sel + (event.shiftKey ? boxes.length - 1 : 1)) % boxes.length; render(); }
  else if (key === "enter") { event.preventDefault(); submit("checked"); }
});

load();
