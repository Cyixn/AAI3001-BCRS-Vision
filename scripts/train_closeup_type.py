"""Train the close-up bottle/can/other classifier with grouped cross-validation (spec 2b).

Model choice and temperature use out-of-fold predictions over train + val, folds by product
group. The photo test split is scored once, after the final model is saved.
"""
import argparse
import collections
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from bcrs_vision.closeup_data import BoxRecord, CloseupDataset, public_records, split_fold
from bcrs_vision.closeup_type import CENTRE_FRACTION, CLASSES, INPUT_SIZE, THRESHOLD, centre_crop, closeup_model, closeup_transform, fit_temperature

SEED = 3001


def source_kind(record):
    return record.source if record.source in ("public", "webcam") else "photo"


def sample_weights(records):
    """Balance classes; within a class, photos, public photos and webcam frames get equal total weight."""
    by_class = collections.Counter(r.label for r in records)
    by_cell = collections.Counter((r.label, source_kind(r)) for r in records)
    weights = []
    for r in records:
        kinds = sum(1 for (label, _), n in by_cell.items() if label == r.label and n)
        weights.append(1 / (len(by_class) * kinds * by_cell[(r.label, source_kind(r))]))
    return weights


def loader(records, root, training, args):
    data = CloseupDataset(records, root, training=training, seed=SEED).preload()
    sampler = WeightedRandomSampler(sample_weights(records), args.samples_per_epoch, replacement=True) if training else None
    return DataLoader(data, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                      persistent_workers=args.workers > 0, pin_memory=True)


def predict(model, data, device):
    model.eval()
    logits, targets = [], []
    with torch.inference_mode():
        for images, labels in data:
            logits.append(model(images.to(device)).float().cpu())
            targets.append(labels)
    return torch.cat(logits), torch.cat(targets)


def train(backbone, train_records, root, args, eval_sets=None, snapshot_epochs=()):
    """Train one model. Returns the model and {epoch: {name: (logits, targets)}} for eval sets."""
    torch.manual_seed(SEED); random.seed(SEED)
    model = closeup_model(backbone, pretrained=True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    data = loader(train_records, root, True, args)
    snapshots = {}
    for epoch in range(1, max(snapshot_epochs or (args.final_epochs,)) + 1):
        model.train()
        total = 0.0
        for images, labels in data:
            optimizer.zero_grad()
            loss = criterion(model(images.to(args.device)), labels.to(args.device))
            loss.backward(); optimizer.step(); total += loss.item() * len(labels)
        print(f"  {backbone} epoch {epoch} loss {total / args.samples_per_epoch:.4f}", flush=True)
        if epoch in snapshot_epochs:
            snapshots[epoch] = {name: predict(model, d, args.device) for name, d in eval_sets.items()}
    return model, snapshots


def metrics(logits, targets, temperature=1.0, threshold=THRESHOLD):
    """Bottle/can quality on true bottle/can rows; 'other' rows reported separately."""
    probs = (logits / temperature).softmax(1)
    confidence, predicted = probs.max(1)
    out = {"n": len(targets)}
    recalls = []
    for i, name in enumerate(CLASSES):
        rows = targets == i
        if rows.any():
            out[f"{name}_recall"] = float((predicted[rows] == i).float().mean())
            if i < 2:
                recalls.append(out[f"{name}_recall"])
    out["balanced_accuracy_bottle_can"] = sum(recalls) / len(recalls) if recalls else None
    container = targets < 2
    shown = container & (predicted < 2) & (confidence >= threshold)
    out["shown_fraction"] = float(shown.sum() / max(1, container.sum()))
    out["shown_accuracy"] = float((predicted[shown] == targets[shown]).float().mean()) if shown.any() else None
    out["confusion_true_rows_predicted_columns"] = [[int(((targets == a) & (predicted == b)).sum())
                                                     for b in range(len(CLASSES))] for a in range(len(CLASSES))]
    return out


def raw_box_tensors(records, root):
    """Test boxes without close-up simulation: the box's centre square, like the scanner (no augmentation)."""
    from PIL import Image
    transform = closeup_transform()
    images, labels = [], []
    for r in records:
        with Image.open(Path(root) / r.image_path) as image:
            crop = centre_crop(image.convert("RGB").crop(tuple(round(v) for v in r.bbox_xyxy)), fraction=1.0)
        images.append(transform(crop)); labels.append(CLASSES.index(r.label))
    return [(torch.stack(images), torch.tensor(labels))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/closeup-v1/manifest.json"))
    parser.add_argument("--public-manifest", type=Path, default=Path("data/external/drinking-waste/manifest.json"))
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/closeup/closeup-v1"))
    parser.add_argument("--backbones", default="mobilenet_v3_large,efficientnet_b0")
    parser.add_argument("--epochs", default="10,20", help="Candidate epoch counts, compared out-of-fold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    started = time.perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = [BoxRecord(**{**r, "bbox_xyxy": tuple(r["bbox_xyxy"])}) for r in manifest["records"]]
    if any("check" in Path(r.image_path).parts for r in records):
        raise SystemExit("check clips must never be used for training")
    trainval = [r for r in records if r.split == "trainval"]
    test = [r for r in records if r.split == "test"]
    public, public_info = [], {"used": False, "reason": f"{args.public_manifest} not found"}
    if args.public_manifest.exists():
        public_manifest = json.loads(args.public_manifest.read_text(encoding="utf-8"))
        test_hashes = {r.sha256 for r in test}
        public = [r for r in public_records(public_manifest) if r.sha256 not in test_hashes]
        public_info = {"used": True, "source": public_manifest["source"], "license": public_manifest["license"],
                       "records": len(public), "manifest_sha256": hashlib.sha256(args.public_manifest.read_bytes()).hexdigest()}
    print(json.dumps({"trainval": collections.Counter(r.label for r in trainval), "test": collections.Counter(r.label for r in test),
                      "public": collections.Counter(r.label for r in public)}), flush=True)
    backbones = args.backbones.split(","); epochs = tuple(int(e) for e in args.epochs.split(","))
    args.final_epochs = max(epochs)

    # 1-3. Out-of-fold logits for every (backbone, epochs) candidate.
    oof = {(b, e): ([], []) for b in backbones for e in epochs}
    oof_webcam = []  # per validation row: is it a real webcam frame?
    folds = {}
    for k in range(args.folds):
        fold_train, fold_val = split_fold(trainval, public, k, args.folds)
        folds[k] = {"train": len(fold_train), "val": dict(collections.Counter(r.label for r in fold_val))}
        if not fold_val:
            continue
        oof_webcam += [r.source == "webcam" for r in fold_val]
        for backbone in backbones:
            print(f"fold {k} {backbone}: train {len(fold_train)} val {len(fold_val)}", flush=True)
            _, snaps = train(backbone, fold_train, args.images_root, args,
                             {"val": loader(fold_val, args.images_root, False, args)}, epochs)
            for e in epochs:
                oof[(backbone, e)][0].append(snaps[e]["val"][0]); oof[(backbone, e)][1].append(snaps[e]["val"][1])
    # Webcam frames match live use, so when present they choose the model and the temperature.
    webcam = torch.tensor(oof_webcam, dtype=torch.bool)
    use_webcam = bool(webcam.any()) and int((webcam & (torch.cat(next(iter(oof.values()))[1]) < 2)).sum()) >= 50
    candidates = {}
    for key, (logits, targets) in oof.items():
        logits, targets = torch.cat(logits), torch.cat(targets)
        if use_webcam:
            logits, targets = logits[webcam], targets[webcam]
        candidates[key] = (logits, targets, metrics(logits, targets))
    best = max(candidates, key=lambda k: candidates[k][2]["balanced_accuracy_bottle_can"] or 0)
    backbone, final_epochs = best
    # 4. Temperature from pooled out-of-fold logits of the chosen setting.
    temperature = fit_temperature(candidates[best][0], candidates[best][1])
    print(f"selected {backbone} {final_epochs} epochs, temperature {temperature}", flush=True)

    # 5. Final model on all train + val (+ public).
    args.final_epochs = final_epochs
    model, _ = train(backbone, trainval + public, args.images_root, args)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "closeup_type", "classes": list(CLASSES), "backbone": backbone,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "temperature": temperature,
                "threshold": THRESHOLD, "input_size": INPUT_SIZE, "centre_fraction": CENTRE_FRACTION,
                "epochs": final_epochs, "seed": SEED}, args.output / "best.pt")

    # 6. Photo test split, once.
    test_sim = predict(model, loader(test, args.images_root, False, args), args.device)
    test_raw = predict(model, raw_box_tensors(test, args.images_root), args.device)
    report = {
        "selected": {"backbone": backbone, "epochs": final_epochs, "temperature": temperature, "threshold": THRESHOLD,
                     "selected_on": "webcam out-of-fold frames" if use_webcam else "all out-of-fold rows"},
        "cross_validation": {f"{b}/{e}": {**candidates[(b, e)][2], "calibrated": metrics(*candidates[(b, e)][:2], temperature)
                                          if (b, e) == best else None} for b, e in candidates},
        "folds": folds, "public": public_info, "seed": SEED, "manifest_counts": manifest["counts"],
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "test_simulated_closeup": metrics(*test_sim, temperature), "test_raw_box": metrics(*test_raw, temperature),
        "args": {k: str(v) for k, v in vars(args).items()}, "elapsed_seconds": round(time.perf_counter() - started, 1),
        "limitations": "Photo test is whole-product held out but is still phone photos, not webcam close-ups; "
                       "the webcam check clips are the acceptance test.",
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected": report["selected"], "test_simulated_closeup": report["test_simulated_closeup"],
                      "test_raw_box": report["test_raw_box"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
