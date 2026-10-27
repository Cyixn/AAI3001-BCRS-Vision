"""Training records and simulated webcam close-ups for the close-up type classifier.

Only reviewed boxes are used. Nothing under ``data/check/`` may ever be read.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

from bcrs_vision.closeup_type import CLASSES


@dataclass(frozen=True)
class BoxRecord:
    image_path: str
    bbox_xyxy: tuple[float, float, float, float]
    label: str
    group: str
    split: str  # "trainval" or "test"
    source: str
    sha256: str


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _checked_path(images_root: Path, image_path: str) -> Path:
    path = (images_root / image_path).resolve()
    if (images_root / "check").resolve() in path.parents:
        raise ValueError("check clips must never be used for training")
    return path


def load_box_records(v1_path: Path, queue_path: Path, c04_path: Path, images_root: Path) -> list[BoxRecord]:
    hashes: dict[str, str] = {}

    def digest(image_path: str) -> str:
        if image_path not in hashes:
            hashes[image_path] = hashlib.sha256(_checked_path(images_root, image_path).read_bytes()).hexdigest()
        return hashes[image_path]

    candidates = []  # (image_path, bbox, label, group, split, source)
    v1 = [r for r in _rows(v1_path) if r.get("review_status") == "reviewed"]
    v1_paths = {r["image_path"] for r in _rows(v1_path)}
    test_groups = set()
    for row in v1:
        split = "test" if row["split"] == "test" else "trainval"
        for obj in row["objects"]:
            group = obj.get("container_id") or row["container_ids"][0]
            if split == "test":
                test_groups.add(group)
            candidates.append((row["image_path"], obj["bbox_xyxy"], obj["class_name"], group, split, "v1"))
    for path, source in ((queue_path, "drive_queue"), (c04_path, "c04")):
        for row in _rows(path):
            if row.get("status") != "checked" or row["image_path"] in v1_paths:
                continue
            # The C04 draft predates the Drive re-import; its photos now live in v1 under new paths.
            if not _checked_path(images_root, row["image_path"]).exists():
                continue
            split = "test" if row["group"] in test_groups else "trainval"
            candidates.append((row["image_path"], row["bbox_xyxy"], row["class_name"], row["group"], split, source))

    records, seen = [], set()
    for image_path, bbox, label, group, split, source in candidates:
        if label not in CLASSES[:2]:
            continue
        key = (digest(image_path), tuple(bbox))
        if key in seen:
            continue
        seen.add(key)
        records.append(BoxRecord(image_path, tuple(float(v) for v in bbox), label, group, split, source,
                                 hashes[image_path]))
    test_hashes = {r.sha256 for r in records if r.split == "test"}
    return [r for r in records if r.split == "test" or r.sha256 not in test_hashes]


def fold_of(group: str, folds: int = 5) -> int:
    return int(hashlib.sha256(group.encode("utf-8")).hexdigest(), 16) % folds


def _overlaps(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def background_records(records: list[BoxRecord], images_root: Path, per_image: int = 1,
                       seed: int = 3001) -> list[BoxRecord]:
    """Square crops that touch no container box, labelled ``other`` (trainval photos only)."""
    from PIL import Image

    rng = random.Random(seed)
    boxes: dict[str, list] = {}
    for r in records:
        boxes.setdefault(r.image_path, []).append(r)
    out = []
    for image_path, rows in boxes.items():
        if rows[0].split != "trainval":
            continue
        with Image.open(_checked_path(images_root, image_path)) as image:
            width, height = image.size
        made = 0
        for _ in range(200):
            if made == per_image:
                break
            side = rng.uniform(0.25, 0.5) * min(width, height)
            x1, y1 = rng.uniform(0, width - side), rng.uniform(0, height - side)
            crop = (x1, y1, x1 + side, y1 + side)
            if any(_overlaps(crop, r.bbox_xyxy) for r in rows):
                continue
            out.append(BoxRecord(image_path, crop, "other", rows[0].group, "trainval", "background", rows[0].sha256))
            made += 1
    return out


def closeup_crop_box(bbox_xyxy, rng: random.Random, min_fraction: float = 0.08):
    """A near-square patch inside the box covering 8-100% of it (log-uniform).

    At 5-7 cm the scanner's 0.70 centre square sees roughly 7-15% of a container's
    visible side, so small patches must be common, not rare.
    """
    x1, y1, x2, y2 = bbox_xyxy
    box_w, box_h = x2 - x1, y2 - y1
    area = math.exp(rng.uniform(math.log(min_fraction), 0.0)) * box_w * box_h
    aspect = rng.uniform(1 / 1.1, 1.1)
    w, h = math.sqrt(area * aspect), math.sqrt(area / aspect)
    scale = min(1.0, box_w / w, box_h / h)  # keep it square when the box is narrow
    w, h = w * scale, h * scale
    left, top = x1 + rng.uniform(0, box_w - w), y1 + rng.uniform(0, box_h - h)
    return left, top, left + w, top + h


def simulate_closeup(image, bbox_xyxy, rng: random.Random, size: int = 224, colour: bool = True,
                     min_fraction: float = 0.08, rotate: bool = True):
    """Turn one reviewed box into something like a 5-7 cm webcam frame of that container.

    ``colour=False`` skips the noise and colour steps and ``rotate=False`` the rotation (used by tests).
    Real webcam frames use a high ``min_fraction`` because they already look like live input.
    """
    import cv2
    import numpy as np
    from PIL import Image

    # 1. Part of the container, square like the scanner's centre crop.
    crop = np.asarray(image.convert("RGB").crop(tuple(round(v) for v in closeup_crop_box(bbox_xyxy, rng, min_fraction))))
    # 2. Any rotation; reflect so no foreign background enters the frame.
    centre = (crop.shape[1] / 2, crop.shape[0] / 2)
    matrix = cv2.getRotationMatrix2D(centre, rng.uniform(0, 360) if rotate else 0.0, 1.0)
    crop = cv2.warpAffine(crop, matrix, (crop.shape[1], crop.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
    frame = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    # 3. Defocus or motion blur.
    if rng.random() < 0.5:
        sigma = rng.uniform(0, 3)
        if sigma > 0.2:
            frame = cv2.GaussianBlur(frame, (0, 0), sigma)
    elif (length := int(rng.uniform(0, 15))) >= 2:
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1 / length
        kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((length / 2 - .5, length / 2 - .5),
                                                                rng.uniform(0, 180), 1.0), (length, length))
        frame = cv2.filter2D(frame, -1, kernel / max(kernel.sum(), 1e-6), borderType=cv2.BORDER_REFLECT_101)
    # 4. Low resolution, compression.
    small = max(8, round(size * rng.uniform(0.25, 1.0)))
    frame = cv2.resize(cv2.resize(frame, (small, small), interpolation=cv2.INTER_AREA), (size, size),
                       interpolation=cv2.INTER_LINEAR)
    ok, encoded = cv2.imencode(".jpg", frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1]
    if colour:
        # 4b. Sensor noise; 5. brightness, contrast, white balance, hue.
        noise = np.random.default_rng(rng.getrandbits(32))
        out = frame.astype(np.float32) + noise.normal(0, rng.uniform(0, 8), frame.shape)
        out = (out - 128) * rng.uniform(0.7, 1.3) + 128 * rng.uniform(0.7, 1.3)
        out *= np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + round(rng.uniform(-0.03, 0.03) * 180)) % 180
        frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return Image.fromarray(np.ascontiguousarray(frame))


def public_records(manifest: dict) -> list[BoxRecord]:
    """Train-only public photos. Uses the detector box when one was found; a record whose
    ``bbox_xyxy`` is None (no container found) is dropped. Without that key the whole image is the box."""
    from PIL import Image

    out = []
    for r in manifest["records"]:
        if "bbox_xyxy" in r:
            if r["bbox_xyxy"] is None:
                continue
            box = tuple(float(v) for v in r["bbox_xyxy"])
        else:
            with Image.open(r["path"]) as image:
                box = (0.0, 0.0, float(image.width), float(image.height))
        out.append(BoxRecord(r["path"], box, r["label"],
                             f"public:{r['sha256'][:12]}", "trainval", "public", r["sha256"]))
    return out


def split_fold(records: list[BoxRecord], public: list[BoxRecord], k: int, folds: int = 5):
    """Hold out fold ``k`` by product group; public records only ever train."""
    val = [r for r in records if fold_of(r.group, folds) == k]
    train = [r for r in records if fold_of(r.group, folds) != k] + list(public)
    return train, val


class CloseupDataset:
    """Map-style dataset of simulated close-ups. Eval mode is fixed per index (spec 2b)."""

    MAX_SIDE = 512

    def __init__(self, records: list[BoxRecord], images_root: Path, training: bool, seed: int = 3001):
        from bcrs_vision.closeup_type import closeup_transform

        self.records = list(records)
        self.images_root = Path(images_root)
        self.training = training
        self.seed = seed
        self.transform = closeup_transform()
        self._cache: dict[int, object] = {}

    def __len__(self):
        return len(self.records)

    def _crop(self, index: int):
        # Decode each 12 MP photo once; keep only its box, reduced. Small public photos are not cached.
        if index not in self._cache:
            from PIL import Image

            r = self.records[index]
            with Image.open(_checked_path(self.images_root, r.image_path)) as image:
                crop = image.convert("RGB").crop(tuple(round(v) for v in r.bbox_xyxy))
            crop.thumbnail((self.MAX_SIDE, self.MAX_SIDE))
            if r.source == "public":
                return crop
            self._cache[index] = crop
        return self._cache[index]

    def preload(self):
        """Fill the crop cache before DataLoader workers copy this dataset."""
        for index, r in enumerate(self.records):
            if r.source != "public":
                self._crop(index)
        return self

    def __getitem__(self, index: int):
        crop = self._crop(index)
        if self.training:
            # torch seeds every DataLoader worker differently; a copied Python RNG would repeat.
            import torch
            rng = random.Random(int(torch.randint(0, 2**62, (1,)).item()))
        else:
            rng = random.Random(self.seed * 100_003 + index)
        webcam = self.records[index].source == "webcam"
        image = simulate_closeup(crop, (0, 0, crop.width, crop.height), rng, min_fraction=0.5 if webcam else 0.08)
        return self.transform(image), CLASSES.index(self.records[index].label)


TRAIN_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def parse_training_clip_name(path: Path) -> tuple[str, str]:
    """``<metal_can|plastic_bottle|other>__<product>__<n>`` -> (label, product)."""
    parts = Path(path).stem.split("__")
    if len(parts) != 3 or parts[0] not in CLASSES or not parts[1] or not parts[2]:
        raise ValueError(f"Training clips must be <metal_can|plastic_bottle|other>__<product>__<n>: {Path(path).name}")
    return parts[0], parts[1]


def webcam_records(clips_root: Path, images_root: Path, rate: float = 4.0) -> list[BoxRecord]:
    """Sample frames from the user's webcam training clips; the box is the scanner's centre square."""
    import cv2
    from bcrs_vision.closeup_type import centre_box

    images_root = Path(images_root)
    out_root = images_root / "processed" / "webcam-train-frames"
    records = []
    for clip in sorted(p for p in Path(clips_root).iterdir() if p.suffix.lower() in TRAIN_VIDEO_SUFFIXES):
        _checked_path(images_root, str(clip.resolve().relative_to(images_root.resolve())))
        label, product = parse_training_clip_name(clip)
        video = cv2.VideoCapture(str(clip))
        next_t, index = 0.0, 0
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if t + 1e-6 < next_t:
                    continue
                next_t += 1 / rate
                index += 1
                path = out_root / clip.stem / f"f{index:05d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                height, width = frame.shape[:2]
                records.append(BoxRecord(path.relative_to(images_root).as_posix(),
                                         tuple(float(v) for v in centre_box(width, height)), label,
                                         f"webcam:{product}", "trainval", "webcam",
                                         hashlib.sha256(path.read_bytes()).hexdigest()))
        finally:
            video.release()
    return records
