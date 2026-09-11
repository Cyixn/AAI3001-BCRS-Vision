from __future__ import annotations

from dataclasses import dataclass
from typing import Any


RULE_VERSION = "visible-evidence-v1"


@dataclass(frozen=True)
class Assessment:
    status: str
    reason_codes: tuple[str, ...]
    warnings: tuple[str, ...]
    rule_version: str = RULE_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "warnings": list(self.warnings),
            "rule_version": self.rule_version,
        }


def assess_visible_evidence(class_name: str, attributes: dict[str, Any]) -> Assessment:
    failures: list[str] = []
    uncertain: list[str] = []
    warnings = [
        "visual pre-screen only; the reverse vending machine makes the official decision",
        "barcode presence does not confirm registry eligibility or container volume",
    ]

    if class_name not in {"plastic_bottle", "metal_can"}:
        failures.append("unsupported_container_type")
    if attributes.get("deposit_mark_visibility") == "not_detected":
        uncertain.append("deposit_mark_not_detected")
    elif attributes.get("deposit_mark_visibility") != "visible":
        uncertain.append("deposit_mark_unclear")
    if attributes.get("barcode_visibility") == "degraded":
        uncertain.append("barcode_degraded")
    elif attributes.get("barcode_visibility") == "not_detected":
        uncertain.append("barcode_not_detected")
    elif attributes.get("barcode_visibility") != "clear":
        uncertain.append("barcode_unclear")
    if attributes.get("label_condition") in {"damaged", "missing"}:
        failures.append("label_missing_or_damaged")
    elif attributes.get("label_condition") not in {"intact"}:
        uncertain.append("label_condition_unclear")
    if attributes.get("deformation") == "severe":
        failures.append("severe_deformation")
    elif attributes.get("deformation") not in {"intact", "light"}:
        uncertain.append("deformation_unclear")
    if attributes.get("liquid_evidence") == "visible":
        failures.append("visible_liquid")
    elif attributes.get("liquid_evidence") != "none_visible":
        uncertain.append("liquid_level_cannot_be_determined")

    if failures:
        return Assessment("likely_ineligible", tuple(dict.fromkeys(failures)), tuple(warnings))
    if uncertain:
        return Assessment("manual_check", tuple(dict.fromkeys(uncertain)), tuple(warnings))
    return Assessment("likely_eligible", (), tuple(warnings))
