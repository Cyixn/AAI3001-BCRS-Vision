"""Fine-tune the close-up bottle/can/other classifier on detector-box crops (box_type.py).

Train: container-multi-v1 train (real train photos plus pasted scenes), with "other" crops
from its no-container frames. Slim cans are sampled extra. Val (multi-v1 val) sets the
temperature (the check threshold is the caller's). Test crops (the 35 real test photos and the 150 scenes) are
scored once per seed; the detection-level test is evaluate_detection_metrics.py --box-type.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import time

SLIM_ASPECT = 2.2   # long side / short side; slim 325 ml cans are about 2.5, 330 ml cans about 1.75
CONTEXT = 0.35      # margin kept around each stored crop so jitter can move the box
STORE_EDGE = 384    # stored crop's longest side, in pixels


@dataclass
class Crop:
    image: object          # PIL image of the item plus CONTEXT margin (None in tests)
    box: tuple             # the item's box inside `image`
    label: str
    source: str


def is_slim_can(crop: Crop) -> bool:
    x1, y1, x2, y2 = crop.box
    w, h = x2 - x1, y2 - y1
    return crop.label == "metal_can" and max(w, h) / max(1e-6, min(w, h)) >= SLIM_ASPECT


def sample_weights(crops: list[Crop], slim_boost: float) -> list[float]:
    """Each class gets equal total weight; within cans, a slim can counts slim_boost times."""
    raw = [slim_boost if is_slim_can(c) else 1.0 for c in crops]
    totals: dict[str, float] = {}
    for c, r in zip(crops, raw):
        totals[c.label] = totals.get(c.label, 0.0) + r
    return [r / (len(totals) * totals[c.label]) for c, r in zip(crops, raw)]


def jitter_box(box, width: int, height: int, rng: random.Random) -> tuple:
    """Mimic an imperfect detector box: shift and resize each side a little."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2 + rng.uniform(-.1, .1) * w, (y1 + y2) / 2 + rng.uniform(-.1, .1) * h
    w, h = w * rng.uniform(.85, 1.15), h * rng.uniform(.85, 1.15)
    nx1, ny1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
    nx2, ny2 = min(float(width), cx + w / 2), min(float(height), cy + h / 2)
    return nx1, ny1, max(nx2, nx1 + 1), max(ny2, ny1 + 1)


def _iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def label_detector_boxes(truths: list, boxes: list, match: float = 0.5, background: float = 0.3) -> list:
    """Training label for each detector box: the item's class at IoU >= match, "other" below
    background with every item, None (skip) in between."""
    labels = []
    for box in boxes:
        best_iou, best_label = max(((_iou(box, t), label) for label, t in truths), default=(0.0, None))
        labels.append(best_label if best_iou >= match else "other" if best_iou < background else None)
    return labels


def read_crops(dataset: Path, split: str, source: str, rng: random.Random, others_per_empty: int = 2,
               keep=lambda stem: True, detector=None) -> list[Crop]:
    """Item crops from YOLO labels; random "other" crops from images with an empty label file.

    keep(stem) picks which photos to read, e.g. to hold some layouts out for val.
    detector(image) -> boxes switches to crops at the detector's boxes, labelled by label_detector_boxes.
    """
    from PIL import Image, ImageOps

    names = {0: "plastic_bottle", 1: "metal_can"}
    crops = []
    for label_path in sorted((dataset / "labels" / split).glob("*.txt")):
        if not keep(label_path.stem):
            continue
        image_path = next((dataset / "images" / split).glob(label_path.stem + ".*"))
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        boxes = []
        for line in label_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                c, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * width, float(cy) * height, float(bw) * width, float(bh) * height
                boxes.append((names[int(c)], (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
        if detector is not None:
            found = detector(image)
            boxes = [(label, box) for label, box in zip(label_detector_boxes(boxes, found), found) if label]
        elif not boxes:
            side = min(width, height)
            for _ in range(others_per_empty):
                w, h = side * rng.uniform(.1, .3), side * rng.uniform(.15, .5)
                x, y = rng.uniform(0, width - w), rng.uniform(0, height - h)
                boxes.append(("other", (x, y, x + w, y + h)))
        for label, (x1, y1, x2, y2) in boxes:
            dx, dy = (x2 - x1) * CONTEXT, (y2 - y1) * CONTEXT
            left, top = max(0, int(x1 - dx)), max(0, int(y1 - dy))
            right, bottom = min(width, int(x2 + dx) + 1), min(height, int(y2 + dy) + 1)
            piece = image.crop((left, top, right, bottom))
            scale = min(1.0, STORE_EDGE / max(piece.size))
            if scale < 1:
                piece = piece.resize((max(1, round(piece.width * scale)), max(1, round(piece.height * scale))))
            box = tuple(v * scale for v in (x1 - left, y1 - top, x2 - left, y2 - top))
            crops.append(Crop(piece, box, label, f"{source}/{split}/{label_path.stem}"))
    return crops


class CropDataset:
    def __init__(self, crops: list[Crop], training: bool):
        from torchvision import transforms
        from bcrs_vision.closeup_type import closeup_transform

        self.crops, self.training = crops, training
        self.colour = transforms.ColorJitter(.3, .3, .25, .03)
        self.normalise = closeup_transform()

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        from bcrs_vision.box_type import box_crop
        from bcrs_vision.closeup_type import CLASSES

        crop = self.crops[index]
        image, box = crop.image, crop.box
        if self.training:
            rng = random.Random(int(torch.randint(0, 2**62, (1,)).item()))
            box = jitter_box(box, image.width, image.height, rng)
            square = box_crop(image, box, pad=rng.uniform(0, .15))
            square = square.rotate(rng.choice((0, 90, 180, 270)))
            if rng.random() < .5:
                square = square.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            square = self.colour(square)
        else:
            square = box_crop(image, box)
        return self.normalise(square), CLASSES.index(crop.label)


def predict(model, crops, device, batch=128):
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    logits, targets = [], []
    with torch.inference_mode():
        for images, labels in DataLoader(CropDataset(crops, False), batch_size=batch, num_workers=0):
            logits.append(model(images.to(device)).float().cpu())
            targets.append(labels)
    return torch.cat(logits), torch.cat(targets)


def scores(logits, targets, temperature: float) -> dict:
    """Bottle/can accuracy on true bottle/can crops: argmax over the two classes, as recheck_classes decides."""
    probs = (logits / temperature).softmax(1)
    container = targets < 2
    two_way = probs[:, :2].argmax(1)
    out = {"n": int(container.sum())}
    for i, name in enumerate(("plastic_bottle", "metal_can")):
        rows = targets == i
        out[f"{name}_recall"] = float((two_way[rows] == i).float().mean()) if rows.any() else None
    out["accuracy"] = float((two_way[container] == targets[container]).float().mean())
    return out


def train_seed(seed: int, train: list[Crop], args):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from bcrs_vision.closeup_type import closeup_model

    torch.manual_seed(seed); random.seed(seed)
    model = closeup_model("mobilenet_v3_large")
    start = torch.load(args.init, map_location="cpu", weights_only=True)
    model.load_state_dict(start["state_dict"])
    model.to(args.device)
    sampler = WeightedRandomSampler(sample_weights(train, args.slim_boost), args.samples_per_epoch, replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    data = DataLoader(CropDataset(train, True), batch_size=args.batch, sampler=sampler, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(data))
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, labels in data:
            optimizer.zero_grad()
            loss = criterion(model(images.to(args.device)), labels.to(args.device))
            loss.backward(); optimizer.step(); schedule.step(); total += loss.item() * len(labels)
        print(f"  seed {seed} epoch {epoch} loss {total / args.samples_per_epoch:.4f}", flush=True)
    return model


def main():
    import torch
    from bcrs_vision.closeup_type import CLASSES, fit_temperature

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--init", type=Path, default=Path("runs/closeup/closeup-v3-webcam/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/box_type/box-type-v1"))
    parser.add_argument("--seeds", default="3001,3002,3003")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--samples-per-epoch", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--slim-boost", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--real-multi", type=Path,
                        help="reviewed real multi-item photos; their train split is added to train and val")
    parser.add_argument("--real-val-layouts", nargs="*", default=["S5"],
                        help="layouts of --real-multi train photos used for val instead of train")
    parser.add_argument("--detector-crops", nargs="*", metavar="DATASET=WEIGHTS[,WEIGHTS]",
                        help="add crops at these detectors' boxes on DATASET's train photos (label_detector_boxes); "
                             "use detectors that were not trained on those photos")
    parser.add_argument("--detector-conf", type=float, default=0.1)
    args = parser.parse_args()
    started = time.perf_counter()
    rng = random.Random(3001)
    multi, real = args.data / "container-multi-v1", args.data / "container-drive-v2-negatives"
    train = read_crops(multi, "train", "multi-v1", rng)
    val = read_crops(multi, "val", "multi-v1", rng)
    if args.real_multi:
        held_out = set(args.real_val_layouts)
        train += read_crops(args.real_multi, "train", "real-multi", rng,
                            keep=lambda stem: stem.split("-")[0] not in held_out)
        val += read_crops(args.real_multi, "train", "real-multi", rng,
                          keep=lambda stem: stem.split("-")[0] in held_out)
    for spec in args.detector_crops or []:
        from ultralytics import YOLO

        dataset, weights = spec.split("=", 1)
        held_out = set(args.real_val_layouts)
        for path in weights.split(","):
            model = YOLO(path)
            detect = lambda image, model=model: model.predict(  # noqa: E731
                image, imgsz=640, conf=args.detector_conf, device=0 if args.device == "cuda" else args.device,
                verbose=False)[0].boxes.xyxy.tolist()
            added = read_crops(Path(dataset), "train", f"det:{Path(path).parent.parent.name}", rng,
                               keep=lambda stem: stem.split("-")[0] not in held_out, detector=detect)
            print(f"{dataset} with {path}: {len(added)} detector-box crops", flush=True)
            train += added
    tests ={"real35": read_crops(real, "test", "drive-v2", rng), "multi150": read_crops(multi, "test", "multi-v1", rng)}
    counts = {name: {label: sum(c.label == label for c in crops) for label in CLASSES} |
              {"slim_can": sum(map(is_slim_can, crops))}
              for name, crops in {"train": train, "val": val, **tests}.items()}
    print(json.dumps(counts), flush=True)
    runs = {}
    for seed in (int(s) for s in args.seeds.split(",")):
        model = train_seed(seed, train, args)
        val_logits, val_targets = predict(model, val, args.device)
        temperature = fit_temperature(val_logits, val_targets)
        run = {"temperature": temperature, "val": scores(val_logits, val_targets, temperature),
               "test": {name: scores(*predict(model, crops, args.device), temperature) for name, crops in tests.items()}}
        out = args.output / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "box_type", "classes": list(CLASSES), "backbone": "mobilenet_v3_large",
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "temperature": temperature,
                    "seed": seed, "init": str(args.init)}, out / "best.pt")
        runs[seed] = run
        print(json.dumps({seed: run}), flush=True)
    median = {"val_accuracy": statistics.median(r["val"]["accuracy"] for r in runs.values())}
    for name in tests:
        median[f"{name}_accuracy"] = statistics.median(r["test"][name]["accuracy"] for r in runs.values())
    report = {"counts": counts, "runs": runs, "median_over_seeds": median,
              "args": {k: str(v) for k, v in vars(args).items()},
              "elapsed_seconds": round(time.perf_counter() - started, 1),
              "limits": "Crops are ground-truth boxes, not detector boxes; real35 shares products with multi150 scenes."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(median, indent=2))


if __name__ == "__main__":
    main()
