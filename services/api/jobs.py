import os
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError

from services.database import get_session_factory
from services.models import OutboxEvent, VideoJob
from services.storage import UploadTooLargeError, delete_upload, save_upload

router = APIRouter(prefix="/v1/videos", tags=["video jobs"])
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@router.post("/jobs", status_code=202)
async def create_video_job(
    file: Annotated[UploadFile, File(description="Video to process")],
) -> dict[str, str]:
    """Commit the job and its dispatch intent in one database transaction."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        await file.close()
        raise HTTPException(status_code=415, detail="Unsupported video format.")

    storage_key = None
    session = None
    try:
        try:
            storage_key, file_size = await save_upload(
                file=file,
                suffix=suffix,
                upload_dir=UPLOAD_DIR,
                max_bytes=MAX_UPLOAD_BYTES,
            )
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail="Video exceeds the configured upload size limit.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        session = get_session_factory()()
        job = VideoJob(
            original_filename=Path(file.filename or "video").name[:255],
            storage_key=storage_key,
            content_type=file.content_type,
            file_size_bytes=file_size,
            status="queued",
        )
        session.add(job)
        session.flush()
        session.add(OutboxEvent(
            job_id=job.id,
            event_type="video.process",
            payload={"job_id": str(job.id)},
        ))
        session.commit()
        return {
            "job_id": str(job.id),
            "status": "queued",
            "message": "Video accepted for background processing.",
        }
    except HTTPException:
        if storage_key:
            delete_upload(storage_key, UPLOAD_DIR)
        raise
    except SQLAlchemyError as exc:
        if session is not None:
            session.rollback()
        # A connection loss during COMMIT can have an ambiguous outcome.
        # Retain the file rather than risk leaving a committed job without input.
        raise HTTPException(status_code=503, detail="Could not create the processing job.") from exc
    finally:
        if session is not None:
            session.close()
        await file.close()


@router.get("/jobs/{job_id}")
def get_video_job(job_id: UUID) -> dict[str, object]:
    """Return status and available advisory results for a job."""
    with get_session_factory()() as session:
        job = session.get(VideoJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Video job not found.")
        return {
            "job_id": str(job.id),
            "status": job.status,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "updated_at": job.updated_at.isoformat() if job.updated_at else None,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "finished_at": job.finished_at.isoformat() if job.finished_at else None,
            "result": job.result if job.status == "completed" else None,
            "error_code": job.error_code if job.status == "failed" else None,
        }
