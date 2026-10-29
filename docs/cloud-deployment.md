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
| `deploy/huggingface/Dockerfile` | CPU-only image: Python 3.11, CPU PyTorch, pinned Ultralytics and zxing-cpp |
| `deploy/huggingface/README.md` | Space card; its front matter tells Hugging Face to build the Dockerfile and serve port 7860 |
| `scripts/deploy_hf_space.py` | Stages the app, the runtime models and the two files above, then uploads them |

The Space contains only `src/bcrs_vision/`, `configs/runtime-models.json`, the
models listed in that manifest, and the two deployment files. Each model is
checked against its recorded SHA-256 before upload. Datasets, tests, docs and
other training runs are never uploaded.

## Deploy or update

From the repository root, with the environment from the README installed:

```powershell
python -m pip install huggingface_hub
hf auth login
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

## Run the container settings locally

`--host` defaults to `127.0.0.1`, so the local console is unchanged. The Space
starts the server with:

```powershell
python -m bcrs_vision.detector_app --device cpu --host 0.0.0.0 --port 7860
```

Use `--host 0.0.0.0` on a laptop only on a trusted network, because any device
on that network can then reach the scanner.

## Known limits

- The basic CPU hardware has no GPU. The live view sends several requests per frame
  (detection, barcode, mark, shape), so live scanning may lag on a phone
  connection; **Capture a still** and **Open photos** are less affected.
  Latency is to be measured and reduced with exported models; see the
  [roadmap](roadmap.md) phase 4.
- Basic CPU Spaces sleep when unused. Open the address a few minutes before a
  demonstration so the first request does not wait for start-up.
- Uploaded frames are processed in memory and are not written to disk by the
  application. A public Space can nevertheless be used by anyone with its
  address.
