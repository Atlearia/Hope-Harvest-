# HopeHarvest inference server

Standalone FastAPI service that accepts shelf photos and returns physical-product
boxes, product names, prices, and associated price-label boxes. The service uses
Grounding DINO for detection and Qwen3-VL for reading product and label crops.
Normal inference requires a CUDA GPU; the default reader was developed on an A100
80 GB. Use one server worker because each worker loads its own models.

All commands below run from this `server/` directory.

## GPU setup

Use a Python environment with CUDA-enabled PyTorch already installed:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-gpu.txt
cp .env.example .env
# Edit .env for your environment, then load it:
set -a
source .env
set +a
bash scripts/start.sh
```

The start script runs `backend.server:app` on `0.0.0.0:8000`. Configuration:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | HTTP port |
| `PYTHON_BIN` | `python` | Python executable |
| `HF_HOME` | `/workspace/.cache/huggingface` | Model cache; choose a writable persistent directory |
| `READER_MODEL` | `Qwen/Qwen3-VL-8B-Instruct` | Reader; `Qwen/Qwen3-VL-2B-Instruct` is also supported |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated exact browser origins; set your app's origin when deploying |
| `SCANNER_API_KEY` | unset | Optional Bearer key; unset means scans need no authentication |

The service does not automatically load `.env`. Export configuration as above or
provide it through your deployment platform. Keep API keys on the calling
application's backend. Public model downloads do not require an API key.

## Docker

```bash
docker build --platform linux/amd64 -t hopeharvest-scanner .
docker run --rm --gpus all -p 8000:8000 --env-file .env -v hopeharvest-models:/workspace hopeharvest-scanner
```

The build context permits only runtime files. Model weights download at startup
and persist in the mounted volume. Wait for `/health` to report `scanner: ready`
before sending normal inference requests.

## API

- `POST /api/scan`: multipart upload with the field `file`.
- `POST /analyze`: alias for `/api/scan`.
- `GET /`, `/health`, `/api/health`: server and model status.
- `GET /docs`, `/openapi.json`: API documentation.
- `POST /api/session`: compatibility no-op; no login or session is required.

```bash
curl --fail-with-body -F 'file=@examples/shelf.png' http://localhost:8000/api/scan
```

When `SCANNER_API_KEY` is set, include `Authorization: Bearer <your-key>`.
Let the HTTP client set the multipart `Content-Type` boundary.

The response includes `image`, `items`, `notes`, timing fields, `model`, and
`detector`. Each item includes `name`, `category`, `product_box`, `price_box`,
`price`, `currency`, `unit`, `original_price`, `discount_percent`, `label_text`,
`price_condition`, and review/confidence fields. Coordinates are
`[x1, y1, x2, y2]` normalized to 0–1000; multiply x by displayed width / 1000
and y by displayed height / 1000. Photos are EXIF-corrected and downscaled to
at most 2048 pixels before model inference.

Shelf-price association is a spatial heuristic and requires review. Unknown
prices or missing label boxes return null. Repeated facings may share a label.
Currency defaults to CAD for model results, with no currency conversion.
Discounts require a visible previous price. Display any `price_condition`
alongside the price; membership and multi-buy prices may have conditions.

Errors use `{"detail":"message"}`: 401 invalid configured API key, 413 oversized
upload, 422 invalid image, 429 busy/rate-limited, 502 inference failure, or 503
models warming/unavailable. Only one inference runs at a time. Retry 429 with
backoff and allow a generous request timeout (the smoke tool uses 240 seconds).

## Tests and smoke check

CPU-only API tests do not load model weights:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Against a running GPU server:

```bash
python scripts/smoke_scan.py --url http://localhost:8000
```

The smoke tool reads `SCANNER_API_KEY` from the environment if set. It writes
JSON and an annotated image to ignored `artifacts/`. Unit tests use an inference
double and do not measure GPU model accuracy.

## Exact-image fixture

The original `examples/dairy-shelf.webp` has an explicit, manually traced
response in `backend/fixtures/dairy-discounts.json`. Matching uses the SHA-256
of the complete file bytes. Re-encoding or changing any byte uses normal
inference instead. The response has 45 visible product boxes, uses NZD, reports
`source: manual_exact_image`, and returns null for `model` and `detector`.
It represents offers photographed in the sample, not current store prices.

This existing behavior includes a five-second artificial response delay, exposed
as `response_delay_ms: 5000`; `inference_ms` stays zero. It works while GPU models
are warming. The sample and fixture are retained because the service and tests
depend on them. To regenerate the fixture and its ignored inspection overlay:

```bash
python scripts/build_manual_fixture.py
```

Model revisions are pinned in `backend/scanner.py` for reproducibility.
