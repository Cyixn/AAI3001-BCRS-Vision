"""Offline Grounding DINO labelling helpers for YOLO training data. Never used by the scanner."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

PROMPT = "aluminium can. plastic bottle."


def class_from_phrase(phrase: str) -> str | None:
    """Map a Grounding DINO phrase to a class; None when it names both classes or neither."""
    words = phrase.lower().split()
    can = "can" in words or "aluminium" in words
    bottle = "bottle" in words or "plastic" in words
    if can == bottle:
        return None
    return "metal_can" if can else "plastic_bottle"


def upright(path: str | Path) -> Image.Image:
    """The image as the workbench and YOLO show it: EXIF orientation applied, RGB."""
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


class GroundingDino:
    def __init__(self, model_id: str, device: str, box_threshold: float = 0.35, text_threshold: float = 0.25):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def detect(self, image: Image.Image, prompt: str = PROMPT) -> list[dict]:
        import torch

        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.box_threshold, text_threshold=self.text_threshold,
            target_sizes=[(image.height, image.width)])[0]
        phrases = result["text_labels"] if "text_labels" in result else result["labels"]
        boxes = [{"bbox_xyxy": [round(float(v), 1) for v in box.tolist()], "phrase": phrase,
                  "class_name": class_from_phrase(phrase), "score": round(float(score), 3)}
                 for box, phrase, score in zip(result["boxes"], phrases, result["scores"])]
        return sorted(boxes, key=lambda b: b["score"], reverse=True)


def iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_duplicates(boxes: list[dict], iou_min: float = 0.7) -> list[dict]:
    """Grounding DINO often boxes one container twice (once per phrase); keep the higher score."""
    kept: list[dict] = []
    for candidate in sorted(boxes, key=lambda b: b["score"], reverse=True):
        if all(iou(candidate["bbox_xyxy"], k["bbox_xyxy"]) < iou_min for k in kept):
            kept.append(candidate)
    return kept


def draft_yolo_lines(boxes: list[dict], width: int, height: int) -> tuple[list[str], list[int]]:
    """YOLO label lines for a multi-item draft, plus the line indices whose class is a guess.

    Drafts are suggestions for a human to correct, never ground truth.
    """
    lines, unsure = [], []
    for box in merge_duplicates(boxes):
        x1, y1, x2, y2 = box["bbox_xyxy"]
        if box["class_name"] is None:
            unsure.append(len(lines))
        category = 1 if box["class_name"] == "metal_can" else 0
        lines.append(f"{category} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines, unsure


def kaggle_records(manifest: dict, detections: dict[str, dict], test_hashes: set[str], images_root: Path,
                   per_class: int = 400, seed: int = 3001) -> tuple[list[dict], dict]:
    """Train-only records: one merged box whose phrase agrees with the Kaggle folder's type."""
    import random

    counts = {"no_box": 0, "several_boxes": 0, "phrase_disagrees": 0, "test_duplicate": 0}
    by_class: dict[str, list[dict]] = {"metal_can": [], "plastic_bottle": []}
    for item in manifest["records"]:
        if item["sha256"] in test_hashes:
            counts["test_duplicate"] += 1
            continue
        relative = Path(item["path"]).relative_to(images_root).as_posix()
        found = detections[relative]
        boxes = merge_duplicates(found["boxes"])
        if not boxes:
            counts["no_box"] += 1
            continue
        if len(boxes) > 1:
            counts["several_boxes"] += 1
            continue
        if boxes[0]["class_name"] != item["label"]:
            counts["phrase_disagrees"] += 1
            continue
        parts = Path(relative)
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{parts.parent.name}-{parts.stem}")
        image_id = f"KAGGLE-{name}"
        by_class[item["label"]].append({
            "image_id": image_id, "image_path": relative, "width": found["width"], "height": found["height"],
            "collector_id": "KAGGLE", "container_ids": [image_id], "session_id": "kaggle-drinking-waste",
            "objects": [{"class_name": item["label"], "bbox_xyxy": boxes[0]["bbox_xyxy"], "container_id": image_id}],
            "review_status": "auto_grounding_dino", "split": "train"})
    records = []
    for label, items in by_class.items():
        items.sort(key=lambda r: r["image_id"])
        chosen = random.Random(seed).sample(items, per_class) if len(items) > per_class else items
        counts[f"kept_{label}"] = len(chosen)
        records += sorted(chosen, key=lambda r: r["image_id"])
    return records, counts


def pick_held_box(boxes: list[dict], width: int, height: int) -> int | None:
    """The hand-held container: large and near the centre (area share x (1 - centre distance))."""
    half_diagonal = (width ** 2 + height ** 2) ** 0.5 / 2

    def score(b: dict) -> float:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        distance = (((x1 + x2) / 2 - width / 2) ** 2 + ((y1 + y2) / 2 - height / 2) ** 2) ** 0.5
        return (x2 - x1) * (y2 - y1) / (width * height) * (1 - distance / half_diagonal)

    return max(range(len(boxes)), key=lambda i: score(boxes[i])) if boxes else None


def crop_around(box: list[float], others: list[list[float]], width: int, height: int, margin: float = 0.25,
                max_other_inside: float = 0.30) -> tuple[list[int], list[float]] | None:
    """Crop to the held container plus a margin, so shelves of unboxed containers mostly drop out.

    Returns (crop_xyxy in whole pixels, box_in_crop), or None when another container would stay
    substantially inside the crop. Other boxes duplicating the held box (IoU >= 0.7) are ignored.
    """
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    crop = [max(0, round(x1 - dx)), max(0, round(y1 - dy)), min(width, round(x2 + dx)), min(height, round(y2 + dy))]
    for other in others:
        if iou(box, other) >= 0.7:
            continue
        area = (other[2] - other[0]) * (other[3] - other[1])
        inside = max(0, min(crop[2], other[2]) - max(crop[0], other[0])) * \
            max(0, min(crop[3], other[3]) - max(crop[1], other[1]))
        if area > 0 and inside / area >= max_other_inside:
            return None
    return crop, [x1 - crop[0], y1 - crop[1], x2 - crop[0], y2 - crop[1]]
