import unittest

from bcrs_vision.assessment.rules import assess_visible_evidence


def clear_attributes():
    return {
        "deposit_mark_visibility": "visible",
        "barcode_visibility": "clear",
        "label_condition": "intact",
        "deformation": "intact",
        "liquid_evidence": "none_visible",
    }


class AssessmentRuleTests(unittest.TestCase):
    def test_clear_visible_evidence_is_likely_eligible(self):
        result = assess_visible_evidence("plastic_bottle", clear_attributes())
        self.assertEqual(result.status, "likely_eligible")
        self.assertEqual(result.reason_codes, ())

    def test_visible_failure_is_likely_ineligible(self):
        attributes = clear_attributes()
        attributes["liquid_evidence"] = "visible"
        result = assess_visible_evidence("plastic_bottle", attributes)
        self.assertEqual(result.status, "likely_ineligible")
        self.assertIn("visible_liquid", result.reason_codes)

    def test_hidden_evidence_requires_manual_check(self):
        attributes = clear_attributes()
        attributes["deposit_mark_visibility"] = "not_detected"
        result = assess_visible_evidence("metal_can", attributes)
        self.assertEqual(result.status, "manual_check")
        self.assertIn("deposit_mark_not_detected", result.reason_codes)

    def test_degraded_barcode_requires_manual_check(self):
        attributes = clear_attributes()
        attributes["barcode_visibility"] = "degraded"
        result = assess_visible_evidence("metal_can", attributes)
        self.assertEqual(result.status, "manual_check")
        self.assertIn("barcode_degraded", result.reason_codes)


if __name__ == "__main__":
    unittest.main()
