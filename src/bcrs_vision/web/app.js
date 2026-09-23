const $ = (id) => document.getElementById(id);
const labels = {
  plastic_bottle: "Plastic bottle",
  metal_can: "Metal can",
  manual_check: "Manual check",
  likely_eligible: "Likely eligible",
  likely_ineligible: "Likely ineligible"
};
const pretty = (value) => String(value).replaceAll("_", " ");
let records = [];

function renderSelection(record, button) {
  document.querySelectorAll(".sample").forEach((node) => node.classList.remove("active"));
  button.classList.add("active");
  $("selected-title").textContent = record.image_id;
  $("review-badge").textContent = pretty(record.review_status);
  const stage = $("image-stage");
  stage.replaceChildren();
  const frame = document.createElement("div");
  frame.className = "image-frame";
  const img = document.createElement("img");
  img.src = record.image_url;
  img.alt = `Photograph ${record.image_id}`;
  frame.append(img);
  for (const object of record.objects) {
    const [x1, y1, x2, y2] = object.bbox_xyxy;
    const box = document.createElement("div");
    box.className = "box";
    box.style.left = `${100 * x1 / record.width}%`;
    box.style.top = `${100 * y1 / record.height}%`;
    box.style.width = `${100 * (x2 - x1) / record.width}%`;
    box.style.height = `${100 * (y2 - y1) / record.height}%`;
    const tag = document.createElement("span");
    tag.textContent = object.container_id;
    box.append(tag);
    frame.append(box);
  }
  stage.append(frame);

  const list = $("assessment-list");
  list.replaceChildren();
  for (const object of record.objects) {
    const card = document.createElement("article");
    card.className = "assessment";
    const top = document.createElement("div");
    top.className = "assessment-top";
    const title = document.createElement("div");
    const h3 = document.createElement("h3");
    h3.textContent = `${object.container_id} · ${labels[object.class_name] || pretty(object.class_name)}`;
    const subtitle = document.createElement("p");
    subtitle.textContent = "Assessment from human-entered attributes";
    title.append(h3, subtitle);
    const status = document.createElement("span");
    status.className = `status ${object.assessment.status}`;
    status.textContent = labels[object.assessment.status] || pretty(object.assessment.status);
    top.append(title, status);
    card.append(top);
    const facts = document.createElement("div");
    facts.className = "facts";
    for (const [key, value] of Object.entries(object.attributes)) {
      const chip = document.createElement("span");
      chip.className = "fact";
      chip.textContent = `${pretty(key)}: ${pretty(value)}`;
      facts.append(chip);
    }
    card.append(facts);
    if (object.assessment.reason_codes.length) {
      const reason = document.createElement("div");
      reason.className = "reasons";
      reason.textContent = `Why: ${object.assessment.reason_codes.map(pretty).join(" · ")}`;
      card.append(reason);
    }
    list.append(card);
  }
}

async function start() {
  try {
    const response = await fetch("/api/records");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    records = data.records;
    const objects = records.flatMap((record) => record.objects);
    $("image-count").textContent = records.length;
    $("object-count").textContent = objects.length;
    $("manual-count").textContent = objects.filter((object) => object.assessment.status === "manual_check").length;
    $("queue-status").textContent = `${records.length} first-pass images`;
    const list = $("sample-list");
    for (const record of records) {
      const button = document.createElement("button");
      button.className = "sample";
      button.type = "button";
      button.setAttribute("role", "listitem");
      const text = document.createElement("span");
      const title = document.createElement("strong");
      title.textContent = record.objects.map((object) => object.container_id).join(", ") || record.image_id;
      const detail = document.createElement("small");
      detail.textContent = record.image_id;
      text.append(title, detail);
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = record.objects.length ? labels[record.objects[0].assessment.status] : "No object";
      button.append(text, pill);
      button.addEventListener("click", () => renderSelection(record, button));
      list.append(button);
    }
    if (records.length) renderSelection(records[0], list.firstElementChild);
  } catch (error) {
    $("queue-status").textContent = "Could not load samples";
    $("image-stage").textContent = `Preview error: ${error.message}`;
  }
}
start();
