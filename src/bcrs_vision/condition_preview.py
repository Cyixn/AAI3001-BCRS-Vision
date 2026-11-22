"""Public-data container shape classifier. Experimental, never a damage measure."""
from __future__ import annotations

import io
import math
from pathlib import Path
import threading
import time

CLASSES = ("intact", "crushed")
INPUT_SIZE = 192


def condition_transform():
    from torchvision import transforms
    from PIL import ImageOps
    return transforms.Compose([
        transforms.Lambda(lambda image: ImageOps.pad(image.convert("RGB"), (INPUT_SIZE, INPUT_SIZE), color=(128, 128, 128))),
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])


def condition_model(pretrained=False):
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    from torch import nn
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def shared_shape_model(head_count: int):
    """One MobileNetV3 backbone feeding one classifier head per container type.

    Returns logits shaped ``[batch, heads, classes]`` so bottles and cans in one
    frame share a single backbone pass. Built by scripts/merge_condition_models.py.
    """
    import torch
    from torch import nn

    class SharedShapeModel(nn.Module):
        def __init__(self):
            super().__init__()
            base = condition_model()
            self.features, self.avgpool = base.features, base.avgpool
            self.heads = nn.ModuleList(condition_model().classifier for _ in range(head_count))

        def forward(self, images):
            features = self.avgpool(self.features(images)).flatten(1)
            return torch.stack([head(features) for head in self.heads], 1)

    return SharedShapeModel()


def crop_region(image, region):
    if (not isinstance(region, (list, tuple)) or len(region) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in region)
            or region[2] <= region[0] or region[3] <= region[1]):
        raise ValueError("Condition region must be four ordered coordinates from 0 to 1")
    # Preserve the detected shape; do not expand into faces/background.
    box = tuple(round(v * (image.width if i % 2 == 0 else image.height)) for i, v in enumerate(region))
    return image.crop(box)


class ConditionPreview:
    session = None  # ONNX Runtime session when loaded with onnx=True

    def __init__(self, weights: Path, onnx: bool = False, threads: int | None = None,
                 *, container_class: str = "plastic_bottle"):
        """With ``onnx``, run the exported best.onnx beside ``weights`` in ONNX Runtime."""
        import torch
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint.get("classes") != list(CLASSES) or not isinstance(checkpoint.get("public_only"), bool):
            raise ValueError("Expected an intact/crushed condition checkpoint that records whether it is public-only")
        # False when team images were added to the public training data.
        self.public_only = checkpoint["public_only"]
        if "heads" in checkpoint:
            # Shared bottle+can checkpoint: each head keeps its own calibration.
            self.heads = {head["container_class"]: (index, float(head["temperature"]), float(head["threshold"]))
                          for index, head in enumerate(checkpoint["heads"])}
            self.supported_classes = list(self.heads)
            self.model = shared_shape_model(len(self.heads))
        else:
            if container_class not in {"plastic_bottle", "metal_can"} or checkpoint.get("container_class", "plastic_bottle") != container_class:
                raise ValueError("Condition checkpoint does not match the requested container class")
            self.container_class = container_class
            self.model = condition_model()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        if onnx:
            import onnxruntime
            from bcrs_vision.onnx_runtime import onnx_weights, session_options
            self.session = onnxruntime.InferenceSession(
                str(onnx_weights(weights)), session_options(threads), providers=["CPUExecutionProvider"])
        self.transform = condition_transform()
        self.threshold = float(checkpoint.get("threshold", .8))
        self.temperature = float(checkpoint.get("temperature", 1))
        self.model_name = weights.parent.name
        self.lock = threading.Lock()

    def _head(self, container_class: str):
        """(logit row, temperature, threshold) for this type, or None when unsupported."""
        heads = getattr(self, "heads", None)
        if heads is not None:
            return heads.get(container_class)
        if container_class == getattr(self, "container_class", "plastic_bottle"):
            return 0, self.temperature, self.threshold
        return None

    def predict(self, image_bytes: bytes, regions: list[list[float]], classes: list[str]):
        from PIL import Image, UnidentifiedImageError
        import torch
        import numpy as np
        import cv2
        if len(regions) != len(classes) or len(regions) > 10:
            raise ValueError("Pass at most ten matching container regions and classes")
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.width * source.height > 50_000_000:
                    raise ValueError("Image dimensions are outside the supported range")
                source.load()
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("The uploaded file is not a readable image") from exc
        started = time.perf_counter()
        observations, tensors, indices = [], [], []
        for index, (region, container_class) in enumerate(zip(regions, classes)):
            crop = crop_region(image, region)
            item = {"index": index, "region": region, "label": "unclear", "confidence": None,
                    "container_class": container_class, "model": self.model_name}
            observations.append(item)
            if self._head(container_class) is None:
                item["reason"] = "This container type is not supported by the loaded condition experiment"
            elif min(crop.size) < 48 or max(crop.size) < 96:
                item["reason"] = "Container is too small in this frame"
            else:
                gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
                if gray.std() < 8 or cv2.Laplacian(gray, cv2.CV_64F).var() < 8:
                    item["reason"] = "Container detail is too faint or blurred"
                else:
                    # Match the upright presentation of the public training
                    # crops without changing shape or choosing the best score.
                    aligned = crop.rotate(90, expand=True) if crop.width > 1.2*crop.height else crop
                    tensors.append(self.transform(aligned))
                    indices.append(index)
        if tensors:
            with self.lock, torch.inference_mode():
                batch = torch.stack(tensors)
                logits = (torch.from_numpy(self.session.run(None, {"images": batch.numpy()})[0])
                          if self.session is not None else self.model(batch))
                if logits.dim() == 2:  # single-type checkpoint: one head
                    logits = logits[:, None]
            for row, index in enumerate(indices):
                head, temperature, threshold = self._head(classes[index])
                scores = (logits[row, head] / temperature).softmax(0).tolist()
                winner = max(range(len(scores)), key=scores.__getitem__)
                observations[index].update({"label": CLASSES[winner] if scores[winner] >= threshold else "unclear",
                    "predicted_class": CLASSES[winner], "confidence": scores[winner],
                    "probabilities": dict(zip(CLASSES, scores)),
                    "reason": "" if scores[winner] >= threshold else "Model is uncertain"})
        return {"observations": observations, "model": self.model_name, "experimental": True,
                "public_only": getattr(self, "public_only", True), "scope": ("container_shape_not_all_damage" if getattr(self, "heads", None) is not None
                          else f"{getattr(self, 'container_class', 'plastic_bottle')}_shape_not_all_damage"),
                "inference_ms": round((time.perf_counter() - started) * 1000, 1)}


class ConditionModels:
    """Route mixed batches to the model for each type, preserving item indexes.

    A shared bottle+can model receives all of its types in one call; a later
    model overrides an earlier one for the same type.
    """
    def __init__(self, *models: ConditionPreview):
        self.models = {category: model for model in models
                       for category in (getattr(model, "supported_classes", None) or [model.container_class])}
        self.supported_classes = list(self.models)

    def predict(self, image_bytes, regions, classes):
        if len(regions) != len(classes) or len(regions) > 10:
            raise ValueError("Pass at most ten matching container regions and classes")
        started = time.perf_counter()
        observations = [{"index": i, "region": region, "label": "unclear", "confidence": None,
                         "container_class": classes[i], "reason": "No condition model loaded for this type"}
                        for i, region in enumerate(regions)]
        for model in dict.fromkeys(self.models.values()):
            indexes = [i for i, value in enumerate(classes) if self.models.get(value) is model]
            if not indexes:
                continue
            result = model.predict(image_bytes, [regions[i] for i in indexes], [classes[i] for i in indexes])
            for index, observation in zip(indexes, result["observations"]):
                observations[index] = {**observation, "index": index, "container_class": classes[index],
                                       "model": result["model"]}
        return {"observations": observations, "model": "class-specific condition models",
                "experimental": True, "scope": "container_shape_not_all_damage",
                "public_only": all(getattr(model, "public_only", True) for model in self.models.values()),
                "inference_ms": round((time.perf_counter()-started)*1000, 1)}
