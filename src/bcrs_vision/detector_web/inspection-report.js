"use strict";

function stableBarcodes(observationCounts, mode) {
  const entries = [...observationCounts].filter(([, count]) => count > 0);
  if (mode === "single_image") return new Set(entries.map(([code]) => code));
  const strongest = Math.max(0, ...entries.map(([, count]) => count));
  if (strongest < 2) return new Set();
  return new Set(entries.filter(([, count]) => count >= 2 &&
    count >= Math.ceil(strongest * 0.6)).map(([code]) => code));
}

function assessInspection(evidence) {
  const barcodes = [...(evidence.barcodes || [])].sort();
  const product = barcodes.length === 1 ? evidence.products?.get(barcodes[0]) : null;
  const classConflict = Boolean(product && evidence.className && product.container_class !== evidence.className);
  const volume = product?.volume_ml ?? null;
  const containerReady = Boolean(evidence.className) &&
    (evidence.mode === "single_image" || evidence.frames >= 3);
  const blockers = [];
  if (!containerReady) blockers.push("container not detected consistently");
  if (barcodes.length !== 1) blockers.push(barcodes.length > 1 ? "conflicting barcodes" : "barcode not decoded");
  if (volume === null) blockers.push("product volume not available");
  return {status: blockers.length ? "scan_incomplete" : "scan_complete", blockers,
    barcodes, product, classConflict, containerReady, volume,
    volumeBasis: product ? "team_photos_not_official_registry" : null};
}

function buildInspectionReport(evidence, modelName, createdAt) {
  const result = assessInspection(evidence);
  const notAssessed = [];
  if (result.volume === null) notAssessed.push("volume");
  notAssessed.push("empty_state", "damage");
  return {
    schema_version: "inspection-report-v3",
    created_at: createdAt,
    model: modelName,
    assessment: result.status,
    official_refund_decision: false,
    reasons: result.blockers,
    capture_mode: evidence.mode || "unknown",
    images_analysed: evidence.images ?? null,
    container: {
      class_name: evidence.className,
      stable_frames: evidence.mode === "single_image" ? null : evidence.frames,
      best_confidence: evidence.bestConfidence,
      varying_views: evidence.mode === "single_image" ? null : evidence.hashes.length,
      coverage_verified: false,
    },
    decoded_barcodes: result.barcodes,
    multiple_barcodes_need_review: result.barcodes.length > 1,
    volume_evidence: result.volume === null ? null : {
      volume_ml: result.volume,
      product_name: result.volumeBasis === "team_photos_not_official_registry" ? result.product.name : null,
      basis: result.volumeBasis,
    },
    deposit_mark_detection: {
      frames_seen: evidence.markSeenFrames || 0,
      best_confidence: evidence.markBestConfidence || 0,
    },
    mark_model_candidate_is_verification: false,
    experimental_condition: evidence.condition || null,
    condition_model_is_damage_verification: false,
    last_frame_quality: evidence.lastFrameQuality,
    not_assessed: notAssessed,
    note: "Automatic camera observations. Experimental bottle shape predictions do not verify all damage or emptiness.",
  };
}

if (typeof module !== "undefined") module.exports = {assessInspection, buildInspectionReport, stableBarcodes};
