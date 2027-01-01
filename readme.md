# Video Intelligence System

A production-oriented video classification API built around the repository's existing MobileNetV2 + BiLSTM Keras model.

Model outputs are advisory signals for human review, not definitive determinations. They must not be the sole basis for consequential decisions.

## Model contract

- Model: `mobile_BILSTM_model.h5`
- Input: 16 sampled frames resized to 64 × 64
- Normalization: pixel values divided by 255
- Output classes: `NonViolence`, `Violence`

The inference adapter preserves the original training preprocessing. Do not change frame sampling or color ordering without retraining and validating the model.

## Architecture

- **API:** validates uploads and commits a job plus its outbox event in one PostgreSQL transaction.
- **PostgreSQL:** authoritative job state and transactional outbox.
- **Outbox dispatcher:** publishes pending events to Redis and recovers jobs whose worker lease expires.
- **Redis/RQ:** transports work to independent worker processes.
- **Worker:** claims jobs with a unique attempt token, refreshes a heartbeat during inference, and commits results only while its token remains current.

Redis is a delivery mechanism, not the source of truth. Publishing is at-least-once; duplicate messages are expected and safely ignored by the atomic job claim. Unexpected worker errors are retried up to `JOB_MAX_ATTEMPTS`.

## Local setup

Use Python 3.11. Create a virtual environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Set valid PostgreSQL and Redis connection strings in `.env`. Do not commit the real file.

### Database migrations

For a **new empty database**:

```bash
.venv/bin/alembic upgrade head
```

For an **existing development database created by the previous `Base.metadata.create_all` version**, first verify that its `video_jobs` table matches migration `0001_video_jobs_baseline`. Then baseline it and apply the new migration:

```bash
.venv/bin/alembic stamp 0001_video_jobs_baseline
.venv/bin/alembic upgrade head
```

Do not run the stamp command on an empty database. Back up important data before migrating. Future schema changes must be new Alembic revisions; do not use `create_all` for production schema evolution.

### Run the services

The API, RQ worker, and outbox dispatcher are separate processes. Run each in its own terminal with the same environment and shared `UPLOAD_DIR`.

API:

```bash
set -a && source .env && set +a
.venv/bin/uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```

RQ worker:

```bash
set -a && source .env && set +a
.venv/bin/rq worker --url "$REDIS_URL" video-processing
```

Outbox dispatcher and stale-job recovery:

```bash
set -a && source .env && set +a
.venv/bin/python -m services.dispatcher
```

The API and worker must see the same uploaded files at the same `UPLOAD_DIR`. Separate-host deployment therefore needs a shared mounted volume or an object-storage adapter; a local disk on the API host is not shared storage.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Process liveness |
| GET | `/ready` | Verify model readiness |
| GET | `/v1/model/status` | Model loading state and input contract |
| POST | `/v1/videos/predict` | Synchronous advisory inference |
| POST | `/v1/videos/jobs` | Create an asynchronous job |
| GET | `/v1/videos/jobs/{job_id}` | Read job status and completed result |

Submit an asynchronous job:

```bash
curl -X POST http://localhost:8000/v1/videos/jobs -F "file=@path/to/video.mp4"
```

Poll the returned job ID:

```bash
curl http://localhost:8000/v1/videos/jobs/<job_id>
```

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection | required |
| `REDIS_URL` | Redis connection | required |
| `UPLOAD_DIR` | Shared upload directory | `uploads` |
| `MAX_UPLOAD_BYTES` | Maximum upload size | 100 MiB |
| `JOB_MAX_ATTEMPTS` | Maximum claimed attempts | `3` |
| `JOB_LEASE_SECONDS` | Time without heartbeat before recovery | `120` |
| `JOB_HEARTBEAT_SECONDS` | Worker heartbeat interval | `20` |
| `OUTBOX_POLL_SECONDS` | Dispatcher polling interval | `2` |
| `OUTBOX_BATCH_SIZE` | Events per dispatcher pass | `50` |
| `ORPHAN_UPLOAD_GRACE_SECONDS` | Age before unreferenced files are removed | `86400` |

Set an ingress/proxy request-body limit as well as `MAX_UPLOAD_BYTES`; application checks alone do not prevent oversized multipart bodies from reaching the server.

The dispatcher removes unreferenced local upload files only after the configured grace period. This safely handles ambiguous database commit outcomes without deleting a file still referenced by a job.

## Docker

Build one image and run it as three services with the same environment and shared upload volume:

```bash
docker build -t video-intelligence .
docker run --rm --env-file .env -p 8000:8000 -v video-uploads:/app/uploads video-intelligence
docker run --rm --env-file .env -v video-uploads:/app/uploads video-intelligence sh -c 'rq worker --url "$REDIS_URL" video-processing'
docker run --rm --env-file .env -v video-uploads:/app/uploads video-intelligence python -m services.dispatcher
```

For production, use managed PostgreSQL and Redis, persistent shared/object storage, TLS, ingress upload limits, and independent health monitoring for all three processes.

## Tests

```bash
.venv/bin/python -m pytest -v
```

CI applies the Alembic migrations against PostgreSQL 16 and runs the test suite on Python 3.11.

## Security and current limitations

This milestone improves delivery and worker recovery; it does **not** make the API safe for unrestricted public exposure. Authentication, job ownership/authorization, quotas/rate limits, private result access, object storage, retention policy, and operational monitoring remain required before public deployment.
