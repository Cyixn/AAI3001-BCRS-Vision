"""Train the public-only WaRP bottle-shape pilot; keep original test separate."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, ImageOps
from bcrs_vision.condition_preview import condition_model, condition_transform, CLASSES, INPUT_SIZE


class Crops(Dataset):
    def __init__(self, records, training=False):
        self.records = records
        self.images = [Image.open(r["path"]).convert("RGB") for r in records]
        self.training = training
        self.transform = condition_transform()
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.RandomAffine(25, translate=(.06, .06), scale=(.75, 1.0), fill=128),
            transforms.ColorJitter(.25, .25, .15, .03),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        image = self.images[i]
        # Same deterministic sideways alignment as condition inference, for every split.
        if image.width > 1.2 * image.height:
            image = image.rotate(90, expand=True)
        image = ImageOps.pad(image, (INPUT_SIZE, INPUT_SIZE), color=(128, 128, 128))
        if self.training:
            image = image.rotate(random.choice((0, 90, 180, 270)))
            image = self.augment(image)
        return self.transform(image), CLASSES.index(self.records[i]["label"])


def evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            logits.append(model(images.to(device)).cpu())
            labels.append(targets)
    return torch.cat(logits), torch.cat(labels)


def metrics(logits, targets, temperature=1, threshold=.8):
    probabilities = (logits / temperature).softmax(1)
    confidence, predicted = probabilities.max(1)
    matrix = [[int(((targets == a) & (predicted == b)).sum()) for b in range(2)] for a in range(2)]
    accepted = confidence >= threshold
    return {"n": len(targets), "accuracy": float((predicted == targets).float().mean()),
            "balanced_accuracy": sum(matrix[i][i] / max(1, sum(matrix[i])) for i in range(2)) / 2,
            "confusion_true_rows_predicted_columns": matrix,
            "accepted": int(accepted.sum()), "unclear": int((~accepted).sum()),
            "accepted_accuracy": float((predicted[accepted] == targets[accepted]).float().mean()) if accepted.any() else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--manifest", type=Path, default=Path("data/external/condition-public/warp/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/condition/warp-mobilenet-v1"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    random.seed(3001); torch.manual_seed(3001)
    manifest = args.manifest
    data = json.loads(manifest.read_text())
    records = data["records"]
    # Exact duplicates across the original test and training pools are removed
    # from training. Validation groups whole source frames, not individual crops.
    test = [r for r in records if r["source_split"] == "test"]
    test_hashes = {r["sha256"] for r in test}
    pool = [r for r in records if r["source_split"] == "train" and r["sha256"] not in test_hashes]
    groups = sorted({r["capture_group"] for r in pool})
    random.shuffle(groups); val_groups = set(groups[:max(1, round(len(groups)*.2))])
    validation = [r for r in pool if r["capture_group"] in val_groups]
    train = [r for r in pool if r["capture_group"] not in val_groups]
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "validation": validation, "test": test}
    (args.output/"split-manifest.json").write_text(json.dumps(splits, indent=2))
    counts = collections.Counter(r["label"] for r in train)
    sampler = WeightedRandomSampler([1/counts[r["label"]] for r in train], len(train), replacement=True)
    loaders = {name: DataLoader(Crops(rows, name == "train"), batch_size=32,
               sampler=sampler if name == "train" else None, num_workers=0) for name, rows in splits.items()}
    model = condition_model(pretrained=True).to(args.device)
    # Freeze early ImageNet features; fine-tune the final feature blocks + head.
    for param in model.features[:9].parameters(): param.requires_grad = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0005, weight_decay=.01)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    best, history = -1, []
    print({name: dict(collections.Counter(r["label"] for r in rows)) for name, rows in splits.items()}, flush=True)
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train(); model.features[:9].eval()
        loss_sum = 0
        for images, targets in loaders["train"]:
            optimizer.zero_grad(); loss = criterion(model(images.to(args.device)), targets.to(args.device))
            loss.backward(); optimizer.step(); loss_sum += loss.item()*len(targets)
        logits, targets = evaluate(model, loaders["validation"], args.device)
        result = metrics(logits, targets); result.update(epoch=epoch+1, train_loss=loss_sum/len(train))
        history.append(result); print(json.dumps(result), flush=True)
        if result["balanced_accuracy"] > best:
            best = result["balanced_accuracy"]
            torch.save({"state_dict": {k:v.cpu() for k,v in model.state_dict().items()}, "classes": list(CLASSES),
                        "public_only": True, "threshold": .8, "temperature": 1., "epoch": epoch+1}, args.output/"best.pt")
    checkpoint = torch.load(args.output/"best.pt", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    val_logits, val_targets = evaluate(model, loaders["validation"], args.device)
    # Temperature chosen on validation only. Test is evaluated once at the end.
    temperatures = [1., 1.25, 1.5, 2., 2.5, 3.]
    temperature = min(temperatures, key=lambda t: torch.nn.functional.cross_entropy(val_logits/t, val_targets).item())
    checkpoint["temperature"] = temperature
    torch.save(checkpoint, args.output/"best.pt")
    test_logits, test_targets = evaluate(model, loaders["test"], args.device)
    report = {"architecture": "torchvision MobileNetV3 Small ImageNet pretrained, two-class head",
        "public_only": True, "source": data["source"], "commit": data["commit"], "license": data["license"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "seed": 3001,
        "split_counts": {name: dict(collections.Counter(r["label"] for r in rows)) for name, rows in splits.items()},
        "best_epoch": checkpoint["epoch"], "temperature": temperature, "threshold": .8,
        "validation": metrics(val_logits, val_targets, temperature), "test": metrics(test_logits, test_targets, temperature),
        "history": history, "elapsed_seconds": round(time.perf_counter()-started, 1),
        "limitations": "WaRP full means nonflat; original same-plant test is not independent webcam or unseen physical bottle validation."}
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["test"]), flush=True)


if __name__ == "__main__": main()
