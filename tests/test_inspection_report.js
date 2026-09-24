const assert = require("node:assert/strict");
const {test} = require("node:test");
const {buildInspectionReport} = require("../src/bcrs_vision/detector_web/inspection-report.js");

test("report preserves evidence without claiming refund eligibility", () => {
  const evidence = {
    className: "plastic_bottle", frames: 3, bestConfidence: 0.84,
    hashes: ["a", "b"], barcodes: new Set(["EAN_13: 8888196176936"]),
    lastFrameQuality: {usable: true, blur_score: 96},
  };
  const report = buildInspectionReport(evidence, "pilot.pt", "2026-09-24T00:00:00.000Z");
  assert.equal(report.assessment, "incomplete_not_refund_verification");
  assert.equal(report.container.varying_views, 2);
  assert.equal(report.container.coverage_verified, false);
  assert.deepEqual(report.decoded_barcodes, ["EAN_13: 8888196176936"]);
  assert.deepEqual(report.not_assessed, ["volume", "deposit_mark", "empty_state", "damage"]);
  assert.equal(report.multiple_barcodes_need_review, false);
});

test("report flags multiple decoded barcodes", () => {
  const evidence = {
    className: null, frames: 0, bestConfidence: 0,
    hashes: [], barcodes: new Set(["EAN_13: 2", "EAN_13: 1"]), lastFrameQuality: null,
  };
  const report = buildInspectionReport(evidence, "pilot.pt", "2026-09-24T00:00:00.000Z");
  assert.deepEqual(report.decoded_barcodes, ["EAN_13: 1", "EAN_13: 2"]);
  assert.equal(report.multiple_barcodes_need_review, true);
});
