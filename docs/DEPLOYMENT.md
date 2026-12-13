# Deployment

The app ships as one Docker image: Streamlit UI on port **7860** (public) and FastAPI on
port **8000** (internal), started by `deploy/start.sh`. It defaults to CPU, the nano
detector, 640 px frames and the offline mock VLM, so it runs on free hardware.

## 1. Hugging Face Spaces (primary)

**You need:** a Hugging Face account and a **write** token
(https://huggingface.co/settings/tokens). An Anthropic API key is optional; without one the
app uses the offline mock VLM.

```powershell
# Windows PowerShell
$env:HF_TOKEN = "hf_..."                        # your write token (never commit it)
.venv\Scripts\python.exe -m pip install huggingface_hub
.venv\Scripts\python.exe deploy/huggingface/deploy.py --space <username>/hbu-tea-assistant
# optional: also copy ANTHROPIC_API_KEY into the Space secrets
.venv\Scripts\python.exe deploy/huggingface/deploy.py --space <username>/hbu-tea-assistant --anthropic-secret
```

```bash
# Linux/macOS
HF_TOKEN=hf_... ./deploy/huggingface/deploy.sh <username>/hbu-tea-assistant
```

The script creates a **Docker Space** (`sdk: docker`, `app_port: 7860`; card in
`deploy/huggingface/README.md`), uploads the repository (without `.venv`, outputs, models
and data), and prints two addresses:

- Space page and build logs: `https://huggingface.co/spaces/<username>/hbu-tea-assistant`
- App: `https://<username>-hbu-tea-assistant.hf.space`

The first build takes about 10–20 minutes (CPU PyTorch, rendering the synthetic samples,
training the classifier, prefetching YOLOv8n and the MediaPipe hand model). Secrets such as
`ANTHROPIC_API_KEY` can also be set by hand under *Settings → Variables and secrets*; the
app reads them as environment variables, and they are never baked into the image.

**Update:** run the same command again (it uploads a new commit and the Space rebuilds).
**Roll back:** on the Space page open *Files → History*, pick the previous commit and use
*Revert*, or re-run the deploy script from an older checkout.

## 2. Docker locally / any VPS

```bash
docker build -t hbu-assistive .
docker run -p 7860:7860 -p 8000:8000 hbu-assistive
# or
docker compose up -d
curl http://localhost:8000/health
```

On a VPS put `deploy/nginx.conf` in front (TLS via certbot). Browsers only allow webcam
access over **HTTPS**.

## 3. Render (alternative)

`render.yaml` is a blueprint using the same Dockerfile (*New → Blueprint*). Use at least
the *standard* plan (2 GB RAM). It sets `HBU_PERCEPTION__DETECT_STRIDE=2` and
`HBU_VIDEO__RESIZE_WIDTH=480` for smaller CPUs.

## Resource limits and tuning

| Resource | Recommendation |
|---|---|
| RAM | ≥ 2 GB (YOLOv8n + MediaPipe ≈ 1 GB resident); 4 GB with the local SmolVLM backend |
| CPU | 2 vCPU (HF free tier) → a few FPS with real perception; the synthetic demo runs much faster |
| Uploads | `app.max_upload_mb` (200), `app.max_processing_s` (900); keep clips short on free tiers |

Environment overrides for constrained hosts: `HBU_PERCEPTION__DETECT_STRIDE=2`,
`HBU_HANDS__EVERY_N_FRAMES=2`, `HBU_VIDEO__RESIZE_WIDTH=480`, `HBU_VIDEO__FPS_TARGET=10`,
`HBU_VLM__BACKENDS='[mock]'`.

## Production hardening already in place

- Environment-based config overrides (`HBU_SECTION__KEY`), JSON-structured logs (`HBU_LOG_JSON=1`).
- Upload type and size validation, a readable-video check, a processing time limit, and one
  analysis at a time.
- Temp files removed after processing; job folders expire after `app.job_ttl_s`.
- `/health` and `/version` endpoints; Docker `HEALTHCHECK`; the container runs as non-root uid 1000.
- No secrets in the image or repo: keys come only from the environment (`.env` is git- and
  docker-ignored).

## Troubleshooting

| Problem | Cause / fix |
|---|---|
| Space stuck on *Building* then *Runtime error: out of memory* | Use CPU-only torch (the Dockerfile does); disable the `local_hf` backend; upgrade hardware |
| Slow start of the first job | Model weights downloading at runtime because the build-time prefetch failed (check the build log); they are cached afterwards |
| Webcam tab cannot access the camera | The page must be served over HTTPS (HF Spaces is); allow camera permission in the browser |
| `Could not obtain detector weights` | Outbound network blocked; copy `yolov8n.pt` into `models/` before building |
| `MediaPipe hand landmarker unavailable` | Same: put `hand_landmarker.task` in `models/` |
| Video does not play in the browser | The H.264 writer was unavailable and the mp4v fallback was used; make sure `imageio-ffmpeg` is installed |
| 413 on upload | File larger than `app.max_upload_mb` |
| No audio in the container | `espeak-ng` is installed for pyttsx3; gTTS needs outbound internet; otherwise feedback stays text-only |
