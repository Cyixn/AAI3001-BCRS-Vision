# CPU image for the hosted scanner. Built by Hugging Face from the folder that
# scripts/deploy_hf_space.py uploads; it is not built from the repository root.
FROM python:3.11-slim

# OpenCV (pulled in by Ultralytics) needs these shared libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app/src \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image far smaller than the default CUDA wheels.
RUN pip install --no-cache-dir --user "torch" "torchvision>=0.24,<0.30" \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user "ultralytics==8.4.160" "zxing-cpp==3.1.1" "onnx==1.23.2" "onnxruntime==1.31.1"

COPY --chown=user . .

EXPOSE 7860
# --onnx runs the best.onnx exports (scripts/export_onnx.py); threads follow the Space's CPU quota.
CMD ["python", "-m", "bcrs_vision.detector_app", "--device", "cpu", "--onnx", "--host", "0.0.0.0", "--port", "7860"]
