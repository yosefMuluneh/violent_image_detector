# Video Intelligence System

A production-oriented video classification API built around the repository's existing MobileNetV2 + BiLSTM Keras model.

The API returns model estimates as advisory signals for human review. Predictions are not definitive determinations about people or events and should not be used as the sole basis for consequential decisions.

## Existing model contract

- **Model:** `mobile_BILSTM_model.h5`
- **Framework:** TensorFlow / Keras
- **Input:** 16 sampled frames, resized to 64 × 64
- **Normalization:** Pixel values divided by 255
- **Output classes:** `NonViolence`, `Violence`

The inference adapter preserves the preprocessing used by the original training workflow. Color ordering and frame sampling should remain consistent with the training pipeline.

## Requirements

- Python 3.11
- pip
- The trained model file in the repository root

## Run locally

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn services.api.main:app --reload --host 0.0.0.0 --port 8000
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Process liveness |
| GET | `/ready` | Verify that the model can load |
| GET | `/v1/model/status` | Model loading state and input contract |
| POST | `/v1/videos/predict` | Submit a video for inference |

Check service health:

```bash
curl http://localhost:8000/health
```

Check model readiness:

```bash
curl http://localhost:8000/ready
```

Inspect model status:

```bash
curl http://localhost:8000/v1/model/status
```

Submit a video:

```bash
curl -X POST http://localhost:8000/v1/videos/predict \
  -F "file=@path/to/video.mp4"
```

Supported extensions: MP4, MOV, AVI, MKV, and WebM.

The default maximum upload size is 100 MiB. Uploaded temporary files are deleted after processing.

## Configuration

`.env.example` is a configuration template. The application reads environment variables directly; it does not automatically load a `.env` file.

For local development, create `.env` and load it before starting the API:

```bash
cp .env.example .env
set -a
source .env
set +a

| Variable | Purpose | Default |
|---|---|---|
| `MODEL_PATH` | Trained model location | `mobile_BILSTM_model.h5` |
| `MAX_UPLOAD_BYTES` | Maximum accepted upload size | `104857600` |
| `HOST` | API bind address | `0.0.0.0` |
| `PORT` | API port | `8000` |

## Docker

Build the image:

```bash
docker build -t video-intelligence-api .
```

Run the container:

```bash
docker run --rm --env-file .env -p 8000:8000 video-intelligence-api
```

To use another port:

```bash
docker run --rm -e PORT=8080 -p 8080:8080 video-intelligence-api
```

## Tests

Run the test suite:

```bash
.venv/bin/python -m pytest -v
```

## Current scope and limitations

M1 establishes the model inference adapter and video-upload API foundation.

Not yet included:

- Background job processing
- Database persistence
- Browser-based live input
- Reviewer workflow
- Authentication and authorization
- Production monitoring
- Deployment automation

**Deployment note:** This milestone is not yet ready for unrestricted public exposure. Authentication, request quotas, ingress-level upload limits, and additional operational safeguards are needed before public deployment.
