"""Can/bottle check on each detected box: the detector finds items, a crop classifier names them.

The classifier is the close-up MobileNetV3 (closeup_type.py) fine-tuned on detector-box crops.
Experimental display aid only; it never establishes refund eligibility.
"""
from __future__ import annotations

from bcrs_vision.closeup_type import CLASSES, INPUT_SIZE

CLASS_IDS = {"plastic_bottle": 0, "metal_can": 1}
PAD = 0.10           # context around the box, as a share of each side
MERGE_IOU = 0.70     # the app's NMS IoU; one item's bottle and can boxes overlap far above this
FILL = (124, 116, 104)  # ImageNet mean, so padding normalises to about zero


def box_crop(image, bbox_xyxy, pad: float = PAD, size: int = INPUT_SIZE):
    """The box plus a margin, padded to a square so a slim can keeps its shape."""
    from PIL import Image

    x1, y1, x2, y2 = bbox_xyxy
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    left, top = max(0, round(x1 - dx)), max(0, round(y1 - dy))
    right, bottom = min(image.width, round(x2 + dx)), min(image.height, round(y2 + dy))
    crop = image.convert("RGB").crop((left, top, max(right, left + 1), max(bottom, top + 1)))
    scale = size / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))))
    square = Image.new("RGB", (size, size), FILL)
    square.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return square


class BoxType:
    """A fine-tuned crop classifier checkpoint (kind "box_type")."""

    def __init__(self, weights, threshold: float = 0.5):
        from pathlib import Path
        import threading
        import torch
        from bcrs_vision.closeup_type import closeup_model, closeup_transform

        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint.get("kind") != "box_type" or checkpoint.get("classes") != list(CLASSES):
            raise ValueError("Expected a box type checkpoint")
        self.model = closeup_model(checkpoint["backbone"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.transform = closeup_transform()
        self.temperature = float(checkpoint["temperature"])
        self.threshold = threshold
        self.model_name = Path(weights).parent.name
        self.lock = threading.Lock()

    def check(self, image, boxes) -> list[dict]:
        """Class probabilities for each box, in order."""
        import torch

        if not boxes:
            return []
        device = next(self.model.parameters()).device
        batch = torch.stack([self.transform(box_crop(image, box)) for box in boxes]).to(device)
        with self.lock, torch.inference_mode():
            probs = (self.model(batch) / self.temperature).softmax(1).tolist()
        return [dict(zip(CLASSES, row)) for row in probs]


def _iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def recheck_classes(detections: list[dict], probabilities: list[dict], threshold: float,
                    merge_iou: float = MERGE_IOU) -> list[dict]:
    """Relabel each box from its crop check, then keep one box per item and class.

    A box keeps the detector's class when neither bottle nor can reaches the threshold,
    and is dropped when "other" reaches it (scanner-view-study-2026-11-06.md).
    """
    relabelled = []
    for detection, probs in zip(detections, probabilities, strict=True):
        if probs["other"] >= threshold:
            continue
        winner = max(CLASS_IDS, key=probs.__getitem__)
        item = {**detection, "detector_class_name": detection["class_name"],
                "type_check": {name: round(float(probs[name]), 4) for name in CLASSES}}
        if probs[winner] >= threshold:
            item.update(class_name=winner, class_id=CLASS_IDS[winner])
        relabelled.append(item)
    kept: list[dict] = []
    for item in sorted(relabelled, key=lambda d: d["confidence"], reverse=True):
        if all(k["class_name"] != item["class_name"] or _iou(k["bbox_xyxy"], item["bbox_xyxy"]) < merge_iou
               for k in kept):
            kept.append(item)
    return kept
