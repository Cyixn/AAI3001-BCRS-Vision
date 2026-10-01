"""Restore the pinned MIT-licensed YuNet face-filter asset for a fresh clone."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen


URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
TARGET = Path(__file__).resolve().parents[1] / "src/bcrs_vision/models/face_detection_yunet_2023mar.onnx"


def main() -> None:
    if TARGET.is_file() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print(f"YuNet already verified: {TARGET}")
        return
    with urlopen(URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("YuNet download did not match the pinned SHA-256")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    temporary = TARGET.with_suffix(".onnx.tmp")
    temporary.write_bytes(data)
    temporary.replace(TARGET)
    print(f"YuNet verified: {TARGET}")


if __name__ == "__main__":
    main()
