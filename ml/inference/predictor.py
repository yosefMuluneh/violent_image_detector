"""Inference adapter for the existing MobileNetV2 + BiLSTM model."""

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
    """Raised when the trained model is unavailable or cannot be loaded."""


@dataclass(frozen=True)
class WindowPrediction:
    start_frame: int
    end_frame: int
    probabilities: dict[str, float]
    predicted_class: str
    video_frame_count: int
    sampled_frame_count: int


class VideoPredictor:
    """Predicts one evenly sampled 16-frame sequence per video."""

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
        except Exception as exc:
            raise ModelNotReadyError(
                f"Could not load model at '{self.model_path}': {exc}"
            ) from exc

        expected_input = (None, SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
        if self._model.input_shape != expected_input:
            self._model = None
            raise ModelNotReadyError(
                f"Unexpected model input shape: {expected_input} required."
            )

        if self._model.output_shape[-1] != len(CLASS_NAMES):
            self._model = None
            raise ModelNotReadyError(
                "Model must output exactly two class probabilities."
            )

    def predict_video(
        self, video_path: str | Path
    ) -> list[WindowPrediction]:
        """Sample 16 evenly spaced frames and classify the resulting sequence."""
        self.load()

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError("The uploaded file could not be opened as a video.")

        try:
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            if frame_count < SEQUENCE_LENGTH:
                raise ValueError(
                    f"Video must contain at least {SEQUENCE_LENGTH} frames."
                )

            skip_frames_window = max(
                int(frame_count / SEQUENCE_LENGTH), 1
            )

            frames: list[np.ndarray] = []
            sampled_indices: list[int] = []

            for frame_counter in range(SEQUENCE_LENGTH):
                frame_index = frame_counter * skip_frames_window

                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()

                if not success:
                    raise ValueError(
                        f"Could not read sampled frame {frame_index}."
                    )

                # Match notebook preprocessing: BGR, 64x64, divide by 255.
                resized_frame = cv2.resize(
                    frame, (IMAGE_WIDTH, IMAGE_HEIGHT)
                )
                frames.append(
                    resized_frame.astype(np.float32) / 255.0
                )
                sampled_indices.append(frame_index)

            batch = np.expand_dims(
                np.asarray(frames, dtype=np.float32), axis=0
            )

            raw = np.asarray(
                self._model.predict(batch, verbose=0)
            )[0]

            if raw.shape != (len(CLASS_NAMES),):
                raise ValueError(
                    f"Expected two model outputs, received {raw.shape}."
                )

            if not np.all(np.isfinite(raw)):
                raise ValueError("Model returned non-finite predictions.")

            probabilities = {
                name: float(value)
                for name, value in zip(CLASS_NAMES, raw)
            }

            predicted_class = CLASS_NAMES[int(np.argmax(raw))]

            return [
                WindowPrediction(
                    start_frame=sampled_indices[0],
                    end_frame=sampled_indices[-1],
                    probabilities=probabilities,
                    predicted_class=predicted_class,
                    video_frame_count=frame_count,
                    sampled_frame_count=len(frames),
                )
            ]

        finally:
            capture.release()
