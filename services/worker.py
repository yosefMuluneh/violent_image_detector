"""Fenced, retryable background inference worker."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import update

from ml.inference.predictor import ModelNotReadyError, VideoPredictor
from services.config import get_heartbeat_seconds, get_job_max_attempts
from services.database import get_session_factory
from services.models import OutboxEvent, VideoJob
from services.storage import delete_upload

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
predictor = VideoPredictor()
NOTICE = (
    "Predictions are model estimates and must be reviewed by a person; "
    "they are not definitive determinations."
)


def _safe_delete_upload(storage_key: str) -> None:
    try:
        delete_upload(storage_key, UPLOAD_DIR)
    except Exception:
        logger.exception("Could not clean up upload %s", storage_key)


def _heartbeat(job_id: uuid.UUID, token: uuid.UUID, stop: threading.Event) -> None:
    interval = get_heartbeat_seconds()
    while not stop.wait(interval):
        try:
            now = datetime.now(timezone.utc)
            with get_session_factory()() as session:
                result = session.execute(
                    update(VideoJob)
                    .where(
                        VideoJob.id == job_id,
                        VideoJob.status == "processing",
                        VideoJob.attempt_token == token,
                    )
                    .values(heartbeat_at=now, updated_at=now)
                )
                session.commit()
                if result.rowcount != 1:
                    logger.warning("Job lease lost for %s", job_id)
                    return
        except Exception:
            # The recovery loop is the fallback if heartbeat persistence fails.
            logger.exception("Heartbeat failed for job %s", job_id)


def _claim_job(job_id: uuid.UUID) -> tuple[uuid.UUID, str] | None:
    token = uuid.uuid4()
    now = datetime.now(timezone.utc)
    with get_session_factory()() as session:
        claimed = session.execute(
            update(VideoJob)
            .where(VideoJob.id == job_id, VideoJob.status == "queued")
            .values(
                status="processing",
                started_at=now,
                heartbeat_at=now,
                attempt_token=token,
                attempt_count=VideoJob.attempt_count + 1,
                error_code=None,
                updated_at=now,
            )
        )
        session.commit()
        if claimed.rowcount != 1:
            return None
        job = session.get(VideoJob, job_id)
        if job is None:
            return None
        return token, job.storage_key


def _finish(
    job_id: uuid.UUID,
    token: uuid.UUID,
    *,
    result: dict | None = None,
    error_code: str | None = None,
    retryable: bool = False,
) -> str:
    """Persist a state transition with the attempt token in the UPDATE predicate."""
    now = datetime.now(timezone.utc)
    with get_session_factory()() as session:
        ownership = (
            VideoJob.id == job_id,
            VideoJob.status == "processing",
            VideoJob.attempt_token == token,
        )

        if retryable:
            retried = session.execute(
                update(VideoJob)
                .where(*ownership, VideoJob.attempt_count < get_job_max_attempts())
                .values(
                    status="queued",
                    error_code=None,
                    attempt_token=None,
                    heartbeat_at=None,
                    finished_at=None,
                    updated_at=now,
                )
            )
            if retried.rowcount == 1:
                session.add(OutboxEvent(
                    job_id=job_id,
                    event_type="video.process",
                    payload={"job_id": str(job_id)},
                ))
                session.commit()
                return "retry_queued"

            # If this attempt still owns the job, the retry budget is exhausted.
            failed = session.execute(
                update(VideoJob)
                .where(*ownership)
                .values(
                    status="failed",
                    error_code=error_code or "processing_failed",
                    attempt_token=None,
                    heartbeat_at=None,
                    finished_at=now,
                    updated_at=now,
                )
            )
            if failed.rowcount == 1:
                session.commit()
                return "failed"
            session.rollback()
            return "lease_lost"

        values = {
            "status": "failed" if error_code else "completed",
            "error_code": error_code,
            "attempt_token": None,
            "heartbeat_at": None,
            "finished_at": now,
            "updated_at": now,
        }
        if result is not None:
            values["result"] = result
        completed = session.execute(
            update(VideoJob).where(*ownership).values(**values)
        )
        if completed.rowcount != 1:
            session.rollback()
            return "lease_lost"
        session.commit()
        return values["status"]


def process_video_job(job_id: str) -> dict[str, str]:
    try:
        parsed_job_id = uuid.UUID(job_id)
    except (ValueError, TypeError, AttributeError):
        return {"status": "failed", "error_code": "invalid_job_id"}

    claimed = _claim_job(parsed_job_id)
    if claimed is None:
        return {"status": "skipped", "reason": "job_not_queued"}

    token, storage_key = claimed
    root = UPLOAD_DIR.resolve()
    key_path = Path(storage_key)
    if (
        not storage_key
        or key_path.is_absolute()
        or len(key_path.parts) != 1
        or key_path.name != storage_key
    ):
        state = _finish(parsed_job_id, token, error_code="invalid_storage_key")
        return {"status": state, "error_code": "invalid_storage_key"}

    video_path = (root / storage_key).resolve()
    if video_path.parent != root or not video_path.is_file():
        state = _finish(parsed_job_id, token, error_code="upload_missing")
        return {"status": state, "error_code": "upload_missing"}

    stop = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat, args=(parsed_job_id, token, stop), daemon=True
    )
    heartbeat.start()
    try:
        predictions = predictor.predict_video(video_path)
        windows = [
            {
                "start_frame": item.start_frame,
                "end_frame": item.end_frame,
                "probabilities": item.probabilities,
                "predicted_class": item.predicted_class,
            }
            for item in predictions
        ]
        result = {
            "status": "completed",
            "review_required": True,
            "video_frame_count": predictions[0].video_frame_count if predictions else 0,
            "frames_analyzed": sum(item.sampled_frame_count for item in predictions),
            "windows": windows,
            "notice": NOTICE,
        }
        state = _finish(parsed_job_id, token, result=result)
    except ModelNotReadyError:
        state = _finish(
            parsed_job_id, token, error_code="model_unavailable", retryable=True
        )
    except ValueError:
        state = _finish(parsed_job_id, token, error_code="invalid_video")
    except Exception:
        logger.exception("Unexpected processing failure for job %s", parsed_job_id)
        state = _finish(
            parsed_job_id, token, error_code="processing_failed", retryable=True
        )
    finally:
        stop.set()
        heartbeat.join(timeout=max(2, get_heartbeat_seconds() + 1))

    if state in {"completed", "failed"}:
        _safe_delete_upload(storage_key)
    return {"status": state, "job_id": str(parsed_job_id)}
