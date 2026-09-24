"""Deposit Mark exporter keeps original-photo augmentation in the training group."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from bcrs_vision.data.mark_dataset import export_mark_dataset


def check_extra_mark_views_stay_in_training_container(tmp_path: Path):
    source = tmp_path / "pilot"
    source.mkdir()
    records = []
    boxes = {}
    for split, container in (("train", "C01-003"), ("val", "C02-001"), ("test", "C03-001")):
        image_id = f"{split}-image"
        Image.new("RGB", (40, 30)).save(source / f"{image_id}.jpg")
        records.append({
            "image_id": image_id, "image_path": f"{image_id}.jpg",
            "width": 40, "height": 30, "container_ids": [container], "split": split,
            "objects": [{"attributes": {"deposit_mark_visibility": "visible"}}],
        })
        boxes[image_id] = [10, 5, 20, 15]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    box_file = tmp_path / "boxes.json"
    box_file.write_text(json.dumps({"status": "assistant_provisional_not_reviewed", "boxes": boxes}), encoding="utf-8")

    extra_root = tmp_path / "raw"
    extra_root.mkdir()
    Image.new("RGB", (40, 30)).save(extra_root / "extra.jpg")
    extra_file = tmp_path / "extra.json"
    extra_file.write_text(json.dumps({
        "status": "assistant_provisional_not_reviewed",
        "images": [{"path": "extra.jpg", "container_id": "C01-003", "bbox": [3, 4, 13, 14]}],
    }), encoding="utf-8")

    summary = export_mark_dataset(manifest, box_file, source, tmp_path / "out", extra_file, extra_root)
    assert summary["train"] == {"images": 2, "positive": 2}
    assert summary["val"] == {"images": 1, "positive": 1}
    assert summary["test"] == {"images": 1, "positive": 1}
    assert (tmp_path / "out/labels/train/raw-extra.txt").is_file()

    extra_file.write_text(json.dumps({
        "status": "assistant_provisional_not_reviewed",
        "images": [{"path": "extra.jpg", "container_id": "C02-001", "bbox": [3, 4, 13, 14]}],
    }), encoding="utf-8")
    try:
        export_mark_dataset(manifest, box_file, source, tmp_path / "rejected", extra_file, extra_root)
    except ValueError as exc:
        assert "not from a training container" in str(exc)
    else:
        raise AssertionError("validation container was allowed into train")


class MarkDatasetTests(unittest.TestCase):
    def test_extra_mark_views_stay_in_training_container(self):
        with tempfile.TemporaryDirectory() as directory:
            check_extra_mark_views_stay_in_training_container(Path(directory))
