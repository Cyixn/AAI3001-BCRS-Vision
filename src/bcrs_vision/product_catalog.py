"""Small, photo-backed product-volume lookup; not an official BCRS registry."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any


def load_product_catalog(path: Path | None = None) -> dict[str, dict[str, Any]]:
    source = path if path is not None else files("bcrs_vision").joinpath("product_catalog.json")
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("product catalog must be a JSON list")
    catalog: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("product catalog entry must be an object")
        barcode = record.get("barcode")
        volume = record.get("volume_ml")
        if not isinstance(barcode, str) or not barcode.isascii() or not barcode.isdigit() or not 8 <= len(barcode) <= 14:
            raise ValueError(f"invalid barcode in product catalog: {barcode!r}")
        if barcode in catalog:
            raise ValueError(f"duplicate barcode in product catalog: {barcode}")
        if type(volume) is not int or volume <= 0:
            raise ValueError(f"invalid volume in product catalog: {barcode}")
        if record.get("container_class") not in {"plastic_bottle", "metal_can"}:
            raise ValueError(f"invalid container class in product catalog: {barcode}")
        if record.get("verification") != "photo_checked":
            raise ValueError(f"product volume is not photo-checked: {barcode}")
        if not record.get("name") or not record.get("evidence_images"):
            raise ValueError(f"missing product provenance: {barcode}")
        catalog[barcode] = record
    return catalog


def match_barcodes(barcodes: list[dict[str, Any]], catalog: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for barcode in barcodes:
        code = barcode.get("value")
        if code not in catalog or code in seen:
            continue
        seen.add(code)
        product = catalog[code]
        matches.append({
            "barcode": code,
            "barcode_type": barcode.get("type", ""),
            "name": product["name"],
            "volume_ml": product["volume_ml"],
            "container_class": product["container_class"],
            "verification": "photo_checked",
            "registry_verified": False,
        })
    return matches
