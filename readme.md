# Video Intelligence System

A production-oriented video classification project built around the repository's
existing MobileNetV2 + BiLSTM Keras model. The service exposes model estimates
for human review; outputs are not definitive determinations about people or events.

## Existing model contract

- Model file: `mobile_BILSTM_model.h5`
- Framework: TensorFlow / Keras
- Input: 16 frames, resized to 64 × 64
- Normalization: pixel values divided by 255
- Output classes: `NonViolence`, `Violence`

The inference adapter preserves the preprocessing visible in the original
`live_runner.py`. Validate color ordering and sampling against the training
notebook before changing preprocessing.

## Run the API locally

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn services.api.main:app --reload --host 0.0.0.0 --port 8000
```

Check readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/model/status
```

Upload a supported video:

```bash
curl -X POST http://localhost:8000/v1/videos/predict \
  -F "file=@path/to/video.mp4"
```

Supported extensions: MP4, MOV, AVI, MKV, and WebM. The default maximum upload
size is 100 MiB and can be changed with `MAX_UPLOAD_BYTES`. Uploaded temporary
files are deleted after inference.

## Docker

```bash
docker build -t video-intelligence-api .
docker run --rm -p 8000:8000 video-intelligence-api
```

## Tests

```bash
pytest -q
```

## Current scope

M1 provides a model adapter and synchronous video-upload API foundation.
Background job processing, database persistence, browser live input, reviewer
workflow, authentication, monitoring, and deployment automation are subsequent
milestones. Do not expose the service publicly until authentication, quotas,
and abuse protections are added.
