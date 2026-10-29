"""Try the separate experimental PSU model on an existing cropped can photo."""
import argparse
import json
from pathlib import Path

from bcrs_vision.condition_preview import ConditionPreview


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("runs/condition/psu-can-mobilenet-v1/best.pt"))
    args = parser.parse_args()
    model = ConditionPreview(args.weights, container_class="metal_can")
    result = model.predict(args.image.read_bytes(), [[0, 0, 1, 1]], ["metal_can"])
    print(json.dumps(result, indent=2))
