"""Compare base vs gdino YOLO runs on the container-drive-v1 test split (scanner-style hits + mAP50)."""
import argparse
import json
from pathlib import Path
from statistics import median

from evaluate_container_scanner import CLASSES, evaluate

SEEDS = (3001, 3002, 3003)
REFERENCES = {"pilot50 (deployed)": "runs/detect/pilot50-yolo26n-seed3001/weights/best.pt",
              "container-drive-v1-seed3001": "runs/detect/container-drive-v1-seed3001/weights/best.pt"}


def verdict(base: list[dict], gdino: list[dict]) -> dict:
    """Pass: median can hits +2 or more over base, median bottle hits drop by at most 1."""
    def medians(runs):
        return {c: median(r["correct_by_class"][c] for r in runs) for c in CLASSES}
    b, g = medians(base), medians(gdino)
    return {"median_base": b, "median_gdino": g,
            "pass": g["metal_can"] >= b["metal_can"] + 2 and g["plastic_bottle"] >= b["plastic_bottle"] - 1}


def map50_by_class(weights: str, dataset: Path) -> dict:
    from ultralytics import YOLO

    metrics = YOLO(weights).val(data=str(dataset / "dataset.yaml"), split="test", device=0, verbose=False,
                                plots=False, project="runs/detect/compare-tmp", exist_ok=True)
    names = {0: "plastic_bottle", 1: "metal_can"}
    return {names[int(i)]: round(float(ap), 3) for i, ap in zip(metrics.box.ap_class_index, metrics.box.ap50)}


def score(name: str, weights: str, dataset: Path) -> dict:
    result = evaluate(Path(weights), dataset)
    return {"name": name, "weights": weights, "correct_by_class": result["correct_by_class"],
            "truth_by_class": result["truth_by_class"], "extra": result["extra"],
            "map50": map50_by_class(weights, dataset)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/container-drive-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/detect/gdino-comparison.json"))
    args = parser.parse_args()
    runs = {v: [score(f"{v}-seed{s}", f"runs/detect/drive-v2-{v}-seed{s}/weights/best.pt", args.dataset)
                for s in SEEDS] for v in ("base", "gdino")}
    references = [score(name, w, args.dataset) for name, w in REFERENCES.items()]
    report = {"runs": runs, "references": references, **verdict(runs["base"], runs["gdino"])}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{'run':30} bottle  can  extra  mAP50 bottle/can")
    for row in references + runs["base"] + runs["gdino"]:
        c, m = row["correct_by_class"], row["map50"]
        print(f"{row['name']:30} {c['plastic_bottle']:6} {c['metal_can']:4} {row['extra']:6}  "
              f"{m.get('plastic_bottle', 0):.3f}/{m.get('metal_can', 0):.3f}")
    print(json.dumps({k: report[k] for k in ("median_base", "median_gdino", "pass")}))


if __name__ == "__main__":
    main()
