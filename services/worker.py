"""Background video-processing worker."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import update

from ml.inference.predictor import ModelNotReadyError, VideoPredictor
from services.database import get_session_factory
from services.models import VideoJob
from services.storage import delete_upload

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))

# The model is loaded lazily by VideoPredictor on the first inference.
predictor = VideoPredictor()

NOTICE = (
    "Predictions are model estimates and must be reviewed by a person; "
    "they are not definitive determinations."
)


def _mark_failed(job_id: uuid.UUID, error_code: str) -> None:
    """Record a safe failure code without exposing internal exceptions."""
    with get_session_factory()() as session:
        session.execute(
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
        session.commit()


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

    video_path = (UPLOAD_DIR.resolve() / storage_key).resolve()

    try:
        # Never allow a database storage key to escape the upload directory.
        if video_path.parent != UPLOAD_DIR.resolve():
            _mark_failed(parsed_job_id, "invalid_storage_key")
            return {"status": "failed", "error_code": "invalid_storage_key"}

        if not video_path.is_file():
            _mark_failed(parsed_job_id, "upload_missing")
            return {"status": "failed", "error_code": "upload_missing"}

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
            session.commit()

            if completed.rowcount != 1:
                return {
                    "status": "skipped",
                    "reason": "job_state_changed",
                }

        return {"status": "completed", "job_id": str(parsed_job_id)}

    except ModelNotReadyError:
        _mark_failed(parsed_job_id, "model_unavailable")
        return {"status": "failed", "error_code": "model_unavailable"}

    except ValueError:
        _mark_failed(parsed_job_id, "invalid_video")
        return {"status": "failed", "error_code": "invalid_video"}

    except Exception:
        # Do not expose internal exception details through the job record.
        _mark_failed(parsed_job_id, "processing_failed")
        raise

    finally:
        delete_upload(storage_key, UPLOAD_DIR)
