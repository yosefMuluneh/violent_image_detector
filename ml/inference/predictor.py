"""Inference adapter for the repository's existing MobileNetV2 + BiLSTM model.

The model is treated as an advisory classifier. Outputs are probabilities for
human review, not definitive determinations about an event.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64
SEQUENCE_LENGTH = 16
CLASS_NAMES = ("NonViolence", "Violence")


class ModelNotReadyError(RuntimeError):
    """Raised when the trained model is not available or cannot be loaded."""


@dataclass(frozen=True)
class WindowPrediction:
    start_frame: int
    end_frame: int
    probabilities: dict[str, float]
    predicted_class: str


class VideoPredictor:
    """Loads the existing Keras model and predicts over 16-frame windows."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        configured_path = model_path or os.getenv(
            "MODEL_PATH", "mobile_BILSTM_model.h5"
        )
        self.model_path = Path(configured_path)
        self._model: Any | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_file():
            raise ModelNotReadyError(
                f"Model file not found at '{self.model_path}'. "
                "Set MODEL_PATH to the existing .h5 model file."
            )
        try:
            from tensorflow.keras.models import load_model

            self._model = load_model(self.model_path, compile=False)
        except Exception as exc:  # TensorFlow can raise several load exceptions.
            raise ModelNotReadyError(
                f"Could not load model at '{self.model_path}': {exc}"
            ) from exc

    def predict_video(
        self,
        video_path: str | Path,
        *,
        max_frames: int = 18_000,
        stride: int = 1,
    ) -> list[WindowPrediction]:
        """Return sliding-window predictions without retaining the source video."""
        self.load()
        if stride < 1:
            raise ValueError("stride must be at least 1")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError("The uploaded file could not be opened as a video.")

        predictions: list[WindowPrediction] = []
        frames: list[np.ndarray] = []
        frame_index = 0
        try:
            while frame_index < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % stride == 0:
                    resized = cv2.resize(
                        frame, (IMAGE_WIDTH, IMAGE_HEIGHT),
                        interpolation=cv2.INTER_AREA,
                    )
                    frames.append(resized.astype(np.float32) / 255.0)
                    if len(frames) > SEQUENCE_LENGTH:
                        frames.pop(0)
                    if len(frames) == SEQUENCE_LENGTH:
                        batch = np.expand_dims(
                            np.asarray(frames, dtype=np.float32), axis=0
                        )
                        raw = np.asarray(self._model.predict(batch, verbose=0))[0]
                        if raw.shape != (len(CLASS_NAMES),):
                            raise ValueError(
                                "Model output shape does not match the expected "
                                f"two classes: received {raw.shape}."
                            )
                        values = np.asarray(raw, dtype=np.float64)
                        probabilities = {
                            name: float(value)
                            for name, value in zip(CLASS_NAMES, values)
                        }
                        predicted_class = CLASS_NAMES[int(np.argmax(values))]
                        predictions.append(
                            WindowPrediction(
                                start_frame=frame_index - (SEQUENCE_LENGTH - 1) * stride,
                                end_frame=frame_index,
                                probabilities=probabilities,
                                predicted_class=predicted_class,
                            )
                        )
                frame_index += 1
        finally:
            capture.release()

        if not predictions:
            raise ValueError(
                "The video did not contain enough readable frames for one "
                f"{SEQUENCE_LENGTH}-frame prediction window."
            )
        return predictions
