import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_catalog_drafts import merge  # noqa: E402

from bcrs_vision.product_catalog import load_product_catalog


def draft(code="9556001330994", decision="accept", **fields):
    base = {"barcode": code, "name": "Milo", "volume_ml": 240, "container_class": "metal_can",
            "evidence_images": ["data/interim/a.jpg"], "reviewed_classes": ["metal_can"],
            "status": "draft", "decision": decision}
    return {**base, **fields}


EXISTING = {"barcode": "8888196176936", "name": "Nat's Bee Honey Lemon", "volume_ml": 1500,
            "container_class": "plastic_bottle", "verification": "photo_checked",
            "evidence_images": ["data/raw/x.jpg"]}


class MergeTest(unittest.TestCase):
    def test_accepted_and_fixed_drafts_are_added(self):
        out = merge([draft(), draft(code="12345678", decision="fix")], [EXISTING])
        self.assertEqual([r["barcode"] for r in out], ["12345678", "8888196176936", "9556001330994"])
        added = next(r for r in out if r["barcode"] == "9556001330994")
        self.assertEqual(added, {"barcode": "9556001330994", "name": "Milo", "volume_ml": 240,
                                 "container_class": "metal_can", "verification": "photo_checked",
                                 "evidence_images": ["data/interim/a.jpg"]})

    def test_rejected_or_undecided_drafts_are_skipped(self):
        out = merge([draft(decision="reject"), draft(code="12345678", decision=None)], [EXISTING])
        self.assertEqual(out, [EXISTING])

    def test_missing_volume_raises_naming_the_barcode(self):
        with self.assertRaisesRegex(ValueError, "9556001330994"):
            merge([draft(volume_ml=None)], [])

    def test_conflict_without_a_type_raises(self):
        with self.assertRaisesRegex(ValueError, "9556001330994"):
            merge([draft(status="conflict", container_class=None)], [])

    def test_conflict_resolved_by_the_user_is_added(self):
        out = merge([draft(status="conflict", container_class="plastic_bottle")], [])
        self.assertEqual(out[0]["container_class"], "plastic_bottle")

    def test_barcode_already_listed_with_different_fields_raises(self):
        with self.assertRaisesRegex(ValueError, "8888196176936"):
            merge([draft(code="8888196176936", volume_ml=500)], [EXISTING])

    def test_result_round_trips_through_load_product_catalog(self):
        out = merge([draft()], [EXISTING])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            self.assertEqual(set(load_product_catalog(path)), {"8888196176936", "9556001330994"})


if __name__ == "__main__":
    unittest.main()
