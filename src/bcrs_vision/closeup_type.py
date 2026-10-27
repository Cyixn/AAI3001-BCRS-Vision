"""Close-up bottle/can classifier for frames where one container fills the webcam view.

Experimental display aid only; it never establishes refund eligibility.
"""
from __future__ import annotations

import io
from pathlib import Path
import threading
import time

CLASSES = ("plastic_bottle", "metal_can", "other")
INPUT_SIZE = 224
CENTRE_FRACTION = 0.70
THRESHOLD = 0.80

BACKBONES = ("mobilenet_v3_large", "efficientnet_b0")


def closeup_transform():
    from torchvision import transforms
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((.485, .456, .406), (.229, .224, .225))])


def closeup_model(backbone: str = "mobilenet_v3_large", pretrained: bool = False):
    from torch import nn
    from torchvision import models
    if backbone == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    else:
        raise ValueError(f"Unknown backbone {backbone!r}")
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def centre_box(width: int, height: int, fraction: float = CENTRE_FRACTION) -> tuple[float, float, float, float]:
    side = fraction * min(width, height)
    left, top = (width - side) / 2, (height - side) / 2
    return left, top, left + side, top + side


def centre_crop(image, fraction: float = CENTRE_FRACTION):
    box = tuple(round(v) for v in centre_box(image.width, image.height, fraction))
    return image.convert("RGB").crop(box).resize((INPUT_SIZE, INPUT_SIZE))


def fit_temperature(logits, targets, grid=(0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3)) -> float:
    import torch.nn.functional as F
    return float(min(grid, key=lambda t: F.cross_entropy(logits / t, targets).item()))


class CloseupType:
    def __init__(self, weights: Path):
        import torch
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint.get("kind") != "closeup_type" or checkpoint.get("classes") != list(CLASSES):
            raise ValueError("Expected a close-up container type checkpoint")
        self.model = closeup_model(checkpoint["backbone"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.transform = closeup_transform()
        self.temperature = float(checkpoint["temperature"])
        self.threshold = float(checkpoint.get("threshold", THRESHOLD))
        self.centre_fraction = float(checkpoint.get("centre_fraction", CENTRE_FRACTION))
        self.model_name = Path(weights).parent.name
        self.lock = threading.Lock()

    def predict(self, image_bytes: bytes) -> dict:
        from PIL import Image, UnidentifiedImageError
        import torch
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.width * source.height > 50_000_000:
                    raise ValueError("Image dimensions are outside the supported range")
                source.load()
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("The uploaded file is not a readable image") from exc
        started = time.perf_counter()
        tensor = self.transform(centre_crop(image, self.centre_fraction)).unsqueeze(0)
        with self.lock, torch.inference_mode():
            scores = (self.model(tensor) / self.temperature).softmax(1)[0].tolist()
        probabilities = dict(zip(CLASSES, scores))
        winner = max(CLASSES, key=probabilities.__getitem__)
        shown = winner != "other" and probabilities[winner] >= self.threshold
        return {"probabilities": probabilities, "label": winner if shown else "unclear",
                "confidence": probabilities[winner], "model": self.model_name, "experimental": True,
                "inference_ms": round((time.perf_counter() - started) * 1000, 1)}


def rolling_mean(samples: list[tuple[float, dict]], now_s: float, window_s: float = 2.0) -> dict[str, float]:
    """Mean probability per class over samples within the window; same rule as closeup-rolling.js."""
    kept = [p for t, p in samples if t <= now_s and now_s - t <= window_s]
    return {c: sum(p.get(c, 0.0) for p in kept) / len(kept) for c in CLASSES}


def clip_result(timeline: list[tuple[float, dict]], true_class: str, threshold: float = THRESHOLD,
                deadline_s: float = 5.0) -> dict:
    """Score one check clip as the scanner would show it (spec pass condition).

    For an ``other`` clip (face, hand, empty frame) it passes only if no type is ever shown.
    """
    if true_class == "other":
        wrong_classes = ("plastic_bottle", "metal_can")
    else:
        wrong_classes = ("metal_can",) if true_class == "plastic_bottle" else ("plastic_bottle",)
    first, peak, wrong = None, 0.0, False
    for t, _ in timeline:
        mean = rolling_mean(timeline, t)
        peak = max(peak, mean[true_class])
        if first is None and mean[true_class] >= threshold:
            first = t
        wrong = wrong or any(mean[c] >= threshold for c in wrong_classes)
    if true_class == "other":
        return {"time_to_correct_s": None, "peak_correct": peak, "wrong_reached": wrong, "passed": not wrong}
    return {"time_to_correct_s": first, "peak_correct": peak, "wrong_reached": wrong,
            "passed": first is not None and first <= deadline_s and not wrong}


def parse_clip_name(path: Path) -> tuple[str, str]:
    container, sep, product = Path(path).stem.partition("__")
    if not sep or not product or container not in CLASSES:
        raise ValueError(f"Clip names must be <plastic_bottle|metal_can|other>__<name>: {Path(path).name}")
    return container, product
