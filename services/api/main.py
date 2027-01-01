"""FastAPI entry point for the video-classification API."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from ml.inference.predictor import ModelNotReadyError, VideoPredictor

MAX_UPLOAD_BYTES = int(
    os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024))
)

if MAX_UPLOAD_BYTES <= 0:
    raise ValueError("MAX_UPLOAD_BYTES must be greater than zero.")

ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

predictor = VideoPredictor()


app = FastAPI(
    title="Video Intelligence API",
    version="0.2.0",
    description=(
        "Video classification service. Model outputs are advisory signals "
        "intended for human review, not definitive determinations."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    """Lightweight process liveness check."""
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> dict[str, str]:
    """Verify that the trained model can be loaded."""
    try:
        await run_in_threadpool(predictor.load)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {"status": "ready"}


@app.get("/v1/model/status")
def model_status() -> dict[str, object]:
    """Return model loading state and expected input contract."""
    return {
        "loaded": predictor.is_loaded,
        "model_path_configured": Path(predictor.model_path).name,
        "input": {
            "frame_width": 64,
            "frame_height": 64,
            "sequence_length": 16,
            "classes": ["NonViolence", "Violence"],
        },
    }


@app.post("/v1/videos/predict")
async def predict_video(
    file: Annotated[UploadFile, File(description="Video file to analyze")],
) -> dict[str, object]:
    """Accept a video and return an advisory model prediction."""
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported video format.",
        )

    temporary_path: str | None = None
    total_bytes = 0

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temporary_path = temp_file.name

            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the configured upload size limit.",
                    )

                temp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=422,
                detail="Uploaded video is empty.",
            )

        try:
            results = await run_in_threadpool(
                predictor.predict_video,
                temporary_path,
            )
        except ModelNotReadyError as exc:
            raise HTTPException(
                status_code=503,
                detail="The prediction model is unavailable.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        return {
            "status": "completed",
            "review_required": True,
            "video_frame_count": results[0].video_frame_count,
            "frames_analyzed": sum(
                item.sampled_frame_count for item in results
            ),
            "windows": [
                {
                    "start_frame": item.start_frame,
                    "end_frame": item.end_frame,
                    "probabilities": item.probabilities,
                    "predicted_class": item.predicted_class,
                }
                for item in results
            ],
            "notice": (
                "Predictions are model estimates and must be reviewed by a "
                "person; they are not definitive determinations."
            ),
        }

    finally:
        await file.close()

        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


# Asynchronous video processing endpoints.
from services.api.jobs import router as jobs_router

app.include_router(jobs_router)
