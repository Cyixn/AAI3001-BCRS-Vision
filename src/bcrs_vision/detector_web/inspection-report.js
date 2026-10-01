"use strict";

function buildInspectionReport(evidence, modelName, createdAt) {
  const barcodes = [...evidence.barcodes].sort();
  const product = barcodes.length === 1 ? evidence.products?.get(barcodes[0]) : null;
  const classConflict = product && evidence.className && product.container_class !== evidence.className;
  const volumeChecked = Boolean(product && !classConflict && product.volume_ml >= 150 && product.volume_ml <= 3000);
  return {
    schema_version: "inspection-report-v1",
    created_at: createdAt,
    model: modelName,
    assessment: "incomplete_not_refund_verification",
    capture_mode: evidence.mode || "unknown",
    images_analysed: evidence.images ?? null,
    container: {
      class_name: evidence.className,
      stable_frames: evidence.mode === "single_image" ? null : evidence.frames,
      best_confidence: evidence.bestConfidence,
      varying_views: evidence.mode === "single_image" ? null : evidence.hashes.length,
      coverage_verified: false,
    },
    decoded_barcodes: barcodes,
    multiple_barcodes_need_review: barcodes.length > 1,
    volume_evidence: volumeChecked ? {
      volume_ml: product.volume_ml,
      product_name: product.name,
      basis: "team_photos_not_official_registry",
    } : null,
    last_frame_quality: evidence.lastFrameQuality,
    not_assessed: [
      ...(!volumeChecked ? ["volume"] : []),
      "deposit_mark", "empty_state", "damage",
    ],
    note: "Visual pre-screen only. The reverse vending machine makes the official decision.",
  };
}

if (typeof module !== "undefined") module.exports = {buildInspectionReport};
