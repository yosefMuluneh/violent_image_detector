"""Background video-processing worker."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import update

from ml.inference.predictor import ModelNotReadyError, VideoPredictor
from services.database import get_session_factory
from services.models import VideoJob
from services.storage import delete_upload

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))

# The model is loaded lazily by VideoPredictor on the first inference.
predictor = VideoPredictor()

NOTICE = (
    "Predictions are model estimates and must be reviewed by a person; "
    "they are not definitive determinations."
)


def _mark_failed(job_id: uuid.UUID, error_code: str) -> bool:
    """Persist a safe failure state. Return True only after a successful commit."""
    try:
        with get_session_factory()() as session:
            result = session.execute(
                update(VideoJob)
                .where(
                    VideoJob.id == job_id,
                    VideoJob.status == "processing",
                )
                .values(
                    status="failed",
                    error_code=error_code,
                    finished_at=datetime.now(timezone.utc),
                )
            )

            if result.rowcount != 1:
                session.rollback()
                return False

            session.commit()
            return True

    except Exception:
        logger.exception("Could not persist failure state for job %s", job_id)
        return False


def _safe_delete_upload(storage_key: str) -> None:
    """Attempt cleanup without masking the job's processing outcome."""
    try:
        delete_upload(storage_key, UPLOAD_DIR)
    except Exception:
        logger.exception("Could not clean up upload %s", storage_key)


def process_video_job(job_id: str) -> dict[str, str]:
    """Process one queued video job."""
    try:
        parsed_job_id = uuid.UUID(job_id)
    except (ValueError, TypeError, AttributeError):
        return {"status": "failed", "error_code": "invalid_job_id"}

    # Claim the job atomically. Duplicate deliveries cannot claim it twice.
    with get_session_factory()() as session:
        claim = session.execute(
            update(VideoJob)
            .where(
                VideoJob.id == parsed_job_id,
                VideoJob.status == "queued",
            )
            .values(
                status="processing",
                started_at=datetime.now(timezone.utc),
                attempt_count=VideoJob.attempt_count + 1,
                error_code=None,
            )
        )
        session.commit()

        if claim.rowcount != 1:
            return {"status": "skipped", "reason": "job_not_queued"}

        job = session.get(VideoJob, parsed_job_id)
        if job is None:
            return {"status": "failed", "error_code": "job_not_found"}

        storage_key = job.storage_key

    # Reject directory traversal and absolute paths before accessing files.
    root = UPLOAD_DIR.resolve()
    key_path = Path(storage_key)

    if (
        not storage_key
        or key_path.is_absolute()
        or len(key_path.parts) != 1
        or key_path.name != storage_key
    ):
        if _mark_failed(parsed_job_id, "invalid_storage_key"):
            # Do not delete anything using an untrusted storage key.
            pass

        return {"status": "failed", "error_code": "invalid_storage_key"}

    video_path = (root / storage_key).resolve()

    if video_path.parent != root:
        _mark_failed(parsed_job_id, "invalid_storage_key")
        return {"status": "failed", "error_code": "invalid_storage_key"}

    if not video_path.is_file():
        if _mark_failed(parsed_job_id, "upload_missing"):
            _safe_delete_upload(storage_key)

        return {"status": "failed", "error_code": "upload_missing"}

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
            "video_frame_count": (
                predictions[0].video_frame_count if predictions else 0
            ),
            "frames_analyzed": sum(
                item.sampled_frame_count for item in predictions
            ),
            "windows": windows,
            "notice": NOTICE,
        }

        # Delete the upload only after the completed state is committed.
        with get_session_factory()() as session:
            completed = session.execute(
                update(VideoJob)
                .where(
                    VideoJob.id == parsed_job_id,
                    VideoJob.status == "processing",
                )
                .values(
                    status="completed",
                    result=result,
                    error_code=None,
                    finished_at=datetime.now(timezone.utc),
                )
            )

            if completed.rowcount != 1:
                session.rollback()
                return {
                    "status": "skipped",
                    "reason": "job_state_changed",
                }

            session.commit()

        _safe_delete_upload(storage_key)

        return {"status": "completed", "job_id": str(parsed_job_id)}

    except ModelNotReadyError:
        if _mark_failed(parsed_job_id, "model_unavailable"):
            _safe_delete_upload(storage_key)

        return {"status": "failed", "error_code": "model_unavailable"}

    except ValueError:
        if _mark_failed(parsed_job_id, "invalid_video"):
            _safe_delete_upload(storage_key)

        return {"status": "failed", "error_code": "invalid_video"}

    except Exception:
        # Keep the upload if failure persistence does not succeed.
        _mark_failed(parsed_job_id, "processing_failed")
        raise
