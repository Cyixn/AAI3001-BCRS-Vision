const assert = require("node:assert/strict");
const {test} = require("node:test");
const {assessInspection, buildInspectionReport, stableBarcodes} = require("../src/bcrs_vision/detector_web/inspection-report.js");

const code = "EAN_13: 8888196176936";
function sample(overrides = {}) {
  return {
    mode: "live", className: "plastic_bottle", frames: 3, bestConfidence: 0.84,
    hashes: ["a", "b"], barcodes: new Set([code]),
    products: new Map([[code, {name: "Nat's Bee Honey Lemon", volume_ml: 1500,
      container_class: "plastic_bottle"}]]),
    lastFrameQuality: {usable: true}, ...overrides,
  };
}

test("automatic report contains observations without a human form", () => {
  const report = buildInspectionReport(sample({markSeenFrames: 4, markBestConfidence: 0.94}), "pilot.pt", "2026-10-07T00:00:00Z");
  assert.equal(report.schema_version, "inspection-report-v3");
  assert.equal(report.assessment, "scan_complete");
  assert.equal(report.human_review, undefined);
  assert.equal(report.official_refund_decision, false);
  assert.deepEqual(report.not_assessed, ["empty_state", "damage"]);
  assert.equal(report.volume_evidence.volume_ml, 1500);
  assert.equal(report.deposit_mark_detection.best_confidence, 0.94);
});

test("unknown product volume remains unavailable", () => {
  const report = buildInspectionReport(sample({products: new Map()}), "pilot.pt", "2026-10-07T00:00:00Z");
  assert.equal(report.assessment, "scan_incomplete");
  assert.equal(report.volume_evidence, null);
  assert.deepEqual(report.not_assessed, ["volume", "empty_state", "damage"]);
});

test("experimental condition is reported without changing readiness or verifying damage", () => {
  const condition = {label: "crushed", confidence: .91, experimental: true, public_only: true};
  const report = buildInspectionReport(sample({condition}), "pilot.pt", "2026-10-08T00:00:00Z");
  assert.deepEqual(report.experimental_condition, condition);
  assert.equal(report.condition_model_is_damage_verification, false);
  assert.equal(report.assessment, "scan_complete");
  assert.equal(report.official_refund_decision, false);
});

test("conflicting decoded products keep volume unknown", () => {
  const report = buildInspectionReport(sample({barcodes: new Set([code, "EAN_13: 2"])}), "pilot.pt", "2026-10-07T00:00:00Z");
  assert.equal(report.assessment, "scan_incomplete");
  assert.equal(report.multiple_barcodes_need_review, true);
  assert.equal(report.volume_evidence, null);
});

test("single image does not claim stable or varying views", () => {
  const evidence = sample({mode: "single_image", images: 1, frames: 1});
  const report = buildInspectionReport(evidence, "pilot.pt", "2026-10-07T00:00:00Z");
  assert.equal(report.container.stable_frames, null);
  assert.equal(report.container.varying_views, null);
});

test("a stray barcode read cannot permanently block a repeatedly read product", () => {
  const counts = new Map([["EAN_13: 9336243003951", 12], ["EAN_8: 34020395", 1]]);
  assert.deepEqual([...stableBarcodes(counts, "live")], ["EAN_13: 9336243003951"]);
  assert.deepEqual([...stableBarcodes(counts, "single_image")],
    ["EAN_13: 9336243003951", "EAN_8: 34020395"]);
  assert.equal(stableBarcodes(new Map([["EAN_13: 1", 1]]), "live").size, 0);
  assert.equal(stableBarcodes(new Map([["EAN_13: 1", 5], ["EAN_8: 2", 4]]), "live").size, 2);
});

test("known barcode confirms printed volume despite a container class disagreement", () => {
  const result = assessInspection(sample({className: "metal_can"}));
  assert.equal(result.volume, 1500);
  assert.equal(result.classConflict, true);
  assert.equal(result.status, "scan_complete");
});
