"use strict";

function smoothLiveBox(previous, current, alpha = 0.4) {
  if (!previous || !current) return current;
  const [x1, y1, x2, y2] = current;
  const [px1, py1, px2, py2] = previous;
  const overlap = Math.max(0, Math.min(x2, px2) - Math.max(x1, px1)) *
    Math.max(0, Math.min(y2, py2) - Math.max(y1, py1));
  const area = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const previousArea = Math.max(0, px2 - px1) * Math.max(0, py2 - py1);
  if (overlap / Math.max(1, area + previousArea - overlap) < 0.25) return current;
  return current.map((value, index) => previous[index] + alpha * (value - previous[index]));
}

function displayContainerClass(detection, product) {
  if (product?.container_class === "plastic_bottle" || product?.container_class === "metal_can") {
    return product.container_class;
  }
  return detection.confidence >= 0.5 ? detection.class_name : null;
}

// Keep a short history for one spatially tracked container. A single contrary
// frame must not change its type; sustained contrary evidence can correct it.
function updateContainerType(history, detection, previousType) {
  const samples = [...history, {type: detection.class_name, score: detection.confidence}].slice(-9);
  const totals = new Map();
  for (const sample of samples) {
    if (sample.score >= 0.5) totals.set(sample.type, (totals.get(sample.type) || 0) + sample.score);
  }
  const ranked = [...totals].sort((a, b) => b[1] - a[1]);
  const winner = ranked[0];
  const type = !winner ? null : previousType && totals.has(previousType) &&
    winner[1] < (totals.get(previousType) || 0) * 1.5 ? previousType : winner[0];
  return {samples, type};
}

function markBelongsToContainer(mark, detections) {
  if (!detections?.length) return true;
  const box = mark.bbox_xyxy;
  if (!box) return false;
  const cx = (box[0] + box[2]) / 2;
  const cy = (box[1] + box[3]) / 2;
  return detections.some((item) => {
    const [x1, y1, x2, y2] = item.bbox_xyxy;
    const pad = 0.03 * Math.max(x2 - x1, y2 - y1);
    return cx >= x1 - pad && cx <= x2 + pad && cy >= y1 - pad && cy <= y2 + pad;
  });
}

function barcodeOverlays(result) {
  return result.barcodes?.length ? result.barcodes : result.barcode_regions || [];
}

function recentMarksForFrame(recent, result, now) {
  if (!recent || now - recent.capturedAt > 600 || recent.width !== result.width || recent.height !== result.height) return [];
  return recent.marks.filter((mark) => {
    if (!markBelongsToContainer(mark, result.detections)) return false;
    const sources = recent.detections.filter(item => markBelongsToContainer(mark, [item]));
    if (!recent.detections.length) return !result.detections.length;
    return sources.some(source => result.detections.some(current => {
      const a = source.bbox_xyxy, b = current.bbox_xyxy;
      const intersection = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
        Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      const area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection;
      return intersection / Math.max(1, area) >= 0.7 &&
        Math.abs(a[0]+a[2]-b[0]-b[2]) / 2 <= result.width * 0.02 &&
        Math.abs(a[1]+a[3]-b[1]-b[3]) / 2 <= result.height * 0.02;
    }));
  });
}

function detailLabelPosition(box, size, frame, obstacles) {
  const [x1, y1, x2, y2] = box;
  const [width, height] = size;
  const overlapArea = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const candidates = [];
  for (const x of [x2 + 6, x1 - width - 6]) {
    for (const rawY of [y1, y2 - height, y1 - height - 6, y2 + 6]) {
      const y = Math.max(0, Math.min(frame[1] - height, rawY));
      const rect = [x, y, x + width, y + height];
      const outside = width * height - overlapArea(rect, [0, 0, ...frame]);
      candidates.push({x, y, rect, score: outside * 10 +
        obstacles.reduce((total, obstacle) => total + overlapArea(rect, obstacle), 0)});
    }
  }
  candidates.sort((a, b) => a.score - b.score);
  return candidates[0];
}

if (typeof module !== "undefined") module.exports = {
  smoothLiveBox, displayContainerClass, updateContainerType, markBelongsToContainer, barcodeOverlays, recentMarksForFrame, detailLabelPosition,
};
