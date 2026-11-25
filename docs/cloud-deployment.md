# Cloud deployment

The hosted scanner runs the same `bcrs_vision.detector_app` server as the local
console, on a CPU Hugging Face Space built from a Docker image. Hosting a
Docker Space on the basic CPU hardware requires the owning account to have a
Hugging Face PRO subscription; a free account can create only static Spaces,
which cannot run the Python server. Phones open
the Space's HTTPS address, which browsers require before granting camera
access; frames are sent to the server and results are returned to the page.
The local console remains the offline fallback for the live demonstration.

## Files

| File | Purpose |
| --- | --- |
| `deploy/huggingface/Dockerfile` | CPU-only image: Python 3.11, CPU PyTorch, pinned Ultralytics, ONNX Runtime and zxing-cpp |
| `deploy/huggingface/README.md` | Space card; its front matter tells Hugging Face to build the Dockerfile and serve port 7860 |
| `scripts/export_onnx.py` | Exports the container, mark and shape models to `best.onnx` beside each `best.pt` |
| `scripts/deploy_hf_space.py` | Stages the app, the runtime models, their ONNX exports and the two files above, then uploads them |

The Space contains only `src/bcrs_vision/`, `configs/runtime-models.json`, the
models listed in that manifest, their ONNX exports, and the two deployment
files. Each manifest model is checked against its recorded SHA-256 before
upload. Datasets, tests, docs and other training runs are never uploaded.

## Optimised models

The Space runs the scanner with `--onnx`, which loads the `best.onnx` files in
ONNX Runtime instead of the PyTorch checkpoints. The `.pt` files are still
uploaded because the shape classifier reads its threshold and temperature from
its checkpoint. ONNX files are gitignored, so export them after each checkout
or model change, before deploying:

```powershell
python scripts/export_onnx.py
```

Both ONNX Runtime and PyTorch default to one thread per host core. A Space
container sees the host's cores but may use only its CPU quota, and the
oversubscription made ONNX several times slower than PyTorch in a 2-core test.
The server therefore reads the cgroup quota (`/sys/fs/cgroup/cpu.max`) and
uses that many threads; `--threads N` overrides it. Measurements are in
[the ONNX benchmark](experiments/onnx-export-benchmark.md).

## Deploy or update

From the repository root, with the environment from the README installed:

```powershell
python -m pip install huggingface_hub
hf auth login
python scripts/export_onnx.py
python scripts/deploy_hf_space.py <hf-username>/bcrs-vision --dry-run
python scripts/deploy_hf_space.py <hf-username>/bcrs-vision
```

`hf auth login` asks for an access token with write permission, created under
Hugging Face **Settings → Access Tokens**. The token is stored by the
Hugging Face client outside the repository; never commit it. Add `--private`
on the first upload to create a private Space. A private Space on a personal
account can be opened only by its owner; change its visibility to public under
the Space's **Settings** before sharing the address.

The first build takes several minutes. Follow it in the Space's **Logs** tab;
the server is ready when it prints `Detector app: http://0.0.0.0:7860`.
Running the script again replaces the uploaded app files with the current
branch's copies and triggers a rebuild.

## Optional can shape model

By default the deployment script stages only the manifest models, so the Space
has a bottle shape model and the phone page shows the can shape check as
unavailable. It never uses the bottle model for cans.

The can model (`runs/condition/psu-can-local-v2/best.pt`) is in Git but is not
in the manifest, because it was trained on Portland State images (no licence
found) and private team photos. **Confirm redistribution permission before
uploading it to a public Space.** There are two ways to include it.

Separate can file, staged at `runs/condition/psu-can-local-v2/best.*` where the
server auto-loads it:

```powershell
python scripts/export_onnx.py --can-condition-weights runs/condition/psu-can-local-v2/best.pt
python scripts/deploy_hf_space.py <hf-username>/bcrs-vision --dry-run --can-condition-weights runs/condition/psu-can-local-v2/best.pt
```

Or one merged bottle+can file. The can head was trained on the bottle model's
frozen backbone, so the merge stores that backbone once with both heads and gives
identical scores. The server prefers it when present:

```powershell
python scripts/merge_condition_models.py
python scripts/deploy_hf_space.py <hf-username>/bcrs-vision --dry-run --shared-condition-weights runs/condition/shape-shared-v2/best.pt
```

`merge_condition_models.py` writes `runs/condition/shape-shared-v2/best.pt` and
its ONNX export, and refuses a can checkpoint whose backbone differs from the
bottle model's. Missing ONNX exports fail staging with an error. Drop `--dry-run`
to upload. `/api/health` then lists `metal_can` alongside `plastic_bottle`.
Scores are model confidence, not damage severity.

## Run the container settings locally

`--host` defaults to `127.0.0.1`, so the local console is unchanged. The Space
starts the server with:

```powershell
python -m bcrs_vision.detector_app --device cpu --onnx --host 0.0.0.0 --port 7860
```

Add `--threads 2` locally to approximate the Space's CPU allowance.

Use `--host 0.0.0.0` on a laptop only on a trusted network, because any device
on that network can then reach the scanner.

## Known limits

- The basic CPU hardware has no GPU. With the ONNX models a live frame takes
  about 0.4 s and a full-photo search about 5 s from Singapore; with PyTorch
  they took about 2 s and 22 s. A phone on a slow connection adds upload time.
- Basic CPU Spaces sleep when unused. Open the address a few minutes before a
  demonstration so the first request does not wait for start-up.
- Uploaded frames are processed in memory and are not written to disk by the
  application. A public Space can nevertheless be used by anyone with its
  address.
