"use strict";

// Machine-style verdict, mirroring the BCRS reverse vending machine:
// accept only a listed barcode with the mark next to it; reject a swapped
// label; everything else is "try again". The camera alone never accepts.
const verdictProduct = typeof trackProduct === "function" ? trackProduct
  : require("./container-tracks.js").trackProduct;

const VERDICT_COPY = {accepted: "Accepted", rejected: "Rejected: type does not match barcode",
  try_again: "Not accepted, try again"};
const TYPE_WORD = {plastic_bottle: "bottle", metal_can: "can"};
const typeWord = type => TYPE_WORD[type] || "unknown";

function cameraContradicts(t, listedType, {still = false} = {}) {
  const votes = t.typeVotes || [];
  const other = votes.filter(v => v.type !== listedType && v.score >= .5);
  const live = other.length >= 6 && other.reduce((sum, v) => sum + v.score, 0) / other.length >= .8;
  if (!still) return live;
  // A still keeps any live votes the track already had, so the live rule still applies.
  const latest = votes.at(-1);
  return live || Boolean(latest && latest.type !== listedType && latest.score >= .8);
}

function markNextToBarcode(mark, code, [width, height]) {
  if (!mark || !code || !mark.frame_box || !code.box || mark.confidence < .75) return false;
  if (Math.abs(mark.seenAt - code.at) > 1500) return false;
  const px = b => [b[0] * width, b[1] * height, b[2] * width, b[3] * height];
  const m = px(mark.frame_box), c = px(code.box);
  const gap = Math.max(0, m[0] - c[2], c[0] - m[2], m[1] - c[3], c[1] - m[3]);
  return gap <= Math.min(c[2] - c[0], c[3] - c[1]);
}

function containerVerdict(t, {still = false, markAvailable = true, frameSize = [1, 1], checks = [], damage = null} = {}) {
  const read = verdictProduct(t, still);
  const listedType = read.product?.container_class || null, cameraType = t.type || null;
  const out = (verdict, reason) => ({verdict, reason, listedType, cameraType});
  if (!read.code) return out("try_again", "barcode not read");
  if (!read.product) return out("try_again", "barcode not in the product list");
  if (cameraContradicts(t, listedType, {still})) {
    const seen = typeWord(listedType === "metal_can" ? "plastic_bottle" : "metal_can");
    return out("rejected", `barcode says ${typeWord(listedType)}, camera sees ${seen}`);
  }
  if (cameraType && cameraType !== listedType) return out("try_again", "camera is unsure of the type");
  if (!still && (t.typeVotes || []).length < 6) return out("try_again", "still checking the type");
  if (!markAvailable) return out("try_again", "mark check is off");
  if (!markNextToBarcode(t.mark, t.codeBoxes?.get(read.code), frameSize))
    return out("try_again", "BCRS mark not seen next to the barcode");
  const problem = checks.find(c => c.state === "fail" || c.state === "warn");
  if (problem) return out("try_again", `${problem.name}: ${problem.detail || problem.state}`);
  if (damage?.level === "heavy") return out("try_again", "heavy damage");
  return out("accepted", "listed barcode with the BCRS mark next to it");
}

if (typeof module !== "undefined") module.exports = {cameraContradicts, markNextToBarcode, containerVerdict, VERDICT_COPY, typeWord};
