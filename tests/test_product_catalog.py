import json
import tempfile
import unittest
from pathlib import Path

from bcrs_vision.product_catalog import load_product_catalog, match_barcodes


class ProductCatalogTests(unittest.TestCase):
    def test_packaged_photo_checked_products_and_match(self):
        catalog = load_product_catalog()
        # The first three hand-checked products must survive every merge.
        self.assertLessEqual({"8888196176936", "9336243003920", "9336243003951"}, set(catalog))
        matches = match_barcodes([
            {"value": "8888196176936", "type": "EAN_13"},
            {"value": "8888196176936", "type": "EAN_13"},
            {"value": "0000000000000", "type": "EAN_13"},
        ], catalog)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["volume_ml"], 1500)
        self.assertEqual(matches[0]["verification"], "photo_checked")
        self.assertFalse(matches[0]["registry_verified"])

    def test_rejects_unverified_or_duplicate_records(self):
        record = {
            "barcode": "12345678", "name": "Example", "volume_ml": 425,
            "container_class": "plastic_bottle", "verification": "pending",
            "evidence_images": ["example.jpg"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps([record]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not photo-checked"):
                load_product_catalog(path)
            record["verification"] = "photo_checked"
            path.write_text(json.dumps([record, record]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate barcode"):
                load_product_catalog(path)


if __name__ == "__main__":
    unittest.main()
