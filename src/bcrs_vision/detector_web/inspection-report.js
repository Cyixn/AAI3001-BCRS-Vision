"use strict";

function buildInspectionReport(evidence, modelName, createdAt) {
  const barcodes = [...evidence.barcodes].sort();
  return {
    schema_version: "inspection-report-v1",
    created_at: createdAt,
    model: modelName,
    assessment: "incomplete_not_refund_verification",
    container: {
      class_name: evidence.className,
      stable_frames: evidence.frames,
      best_confidence: evidence.bestConfidence,
      varying_views: evidence.hashes.length,
      coverage_verified: false,
    },
    decoded_barcodes: barcodes,
    multiple_barcodes_need_review: barcodes.length > 1,
    last_frame_quality: evidence.lastFrameQuality,
    not_assessed: ["volume", "deposit_mark", "empty_state", "damage"],
    note: "Visual pre-screen only. The reverse vending machine makes the official decision.",
  };
}

if (typeof module !== "undefined") module.exports = {buildInspectionReport};
