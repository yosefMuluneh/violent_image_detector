import os
from uuid import UUID
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError

from services.database import get_session_factory
from services.models import VideoJob
from services.queue import get_video_queue
from services.storage import (
    UploadTooLargeError,
    delete_upload,
    save_upload,
)

router = APIRouter(prefix="/v1/videos", tags=["video jobs"])

MAX_UPLOAD_BYTES = int(
    os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024))
)
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@router.post("/jobs", status_code=202)
async def create_video_job(
    file: Annotated[UploadFile, File(description="Video to process")],
) -> dict[str, str]:
    """Save a video, create its database job, and enqueue background work."""

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_SUFFIXES:
        await file.close()
        raise HTTPException(
            status_code=415,
            detail="Unsupported video format.",
        )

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
            raise HTTPException(
                status_code=413,
                detail="Video exceeds the configured upload size limit.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        session = get_session_factory()()

        job = VideoJob(
            original_filename=Path(file.filename or "video").name[:255],
            storage_key=storage_key,
            content_type=file.content_type,
            file_size_bytes=file_size,
            status="queued",
        )

        try:
            session.add(job)
            session.commit()
            session.refresh(job)
        except SQLAlchemyError as exc:
            session.rollback()
            delete_upload(storage_key, UPLOAD_DIR)
            storage_key = None
            raise HTTPException(
                status_code=503,
                detail="Could not create the processing job.",
            ) from exc

        try:
            queue = get_video_queue()
            queue.enqueue(
                "services.worker.process_video_job",
                str(job.id),
                job_id=str(job.id),
                job_timeout=900,
                result_ttl=86400,
                failure_ttl=604800,
            )
        except Exception as exc:
            # Keep the database record, but never report a queued job
            # when Redis did not accept it.
            job.status = "failed"
            job.error_code = "queue_enqueue_failed"

            try:
                session.commit()
            except SQLAlchemyError:
                session.rollback()

            delete_upload(storage_key, UPLOAD_DIR)
            storage_key = None

            raise HTTPException(
                status_code=503,
                detail="The processing queue is unavailable. Please retry.",
            ) from exc

        return {
            "job_id": str(job.id),
            "status": "queued",
            "message": "Video accepted for background processing.",
        }

    finally:
        if session is not None:
            session.close()

        await file.close()



@router.get("/jobs/{job_id}")
def get_video_job(job_id: UUID) -> dict[str, object]:
    """Return the status and available result for a video job."""

    with get_session_factory()() as session:
        job = session.get(VideoJob, job_id)

        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Video job not found.",
            )

        return {
            "job_id": str(job.id),
            "status": job.status,
            "created_at": (
                job.created_at.isoformat() if job.created_at else None
            ),
            "updated_at": (
                job.updated_at.isoformat() if job.updated_at else None
            ),
            "started_at": (
                job.started_at.isoformat() if job.started_at else None
            ),
            "finished_at": (
                job.finished_at.isoformat() if job.finished_at else None
            ),
            "result": job.result if job.status == "completed" else None,
            "error_code": job.error_code if job.status == "failed" else None,
        }
