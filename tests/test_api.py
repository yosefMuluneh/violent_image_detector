from pathlib import Path

from fastapi.testclient import TestClient

from services.api.main import app

client = TestClient(app)

TEST_VIDEO = (
    Path(__file__).resolve().parents[1]
    / "test_videos"
    / "Output-Test-Video.mp4"
)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_status_reports_existing_model_contract() -> None:
    response = client.get("/v1/model/status")
    assert response.status_code == 200
    body = response.json()
    assert body["input"]["frame_width"] == 64
    assert body["input"]["frame_height"] == 64
    assert body["input"]["sequence_length"] == 16
    assert body["input"]["classes"] == ["NonViolence", "Violence"]


def test_predict_rejects_unsupported_file_type() -> None:
    response = client.post(
        "/v1/videos/predict",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_uploads_real_video() -> None:
    assert TEST_VIDEO.is_file(), f"Missing test video: {TEST_VIDEO}"

    with TEST_VIDEO.open("rb") as video_file:
        response = client.post(
            "/v1/videos/predict",
            files={
                "file": (
                    TEST_VIDEO.name,
                    video_file,
                    "video/mp4",
                )
            },
        )

    assert response.status_code == 200, response.text

    body = response.json()

    assert body["status"] == "completed"
    assert body["review_required"] is True
    assert body["video_frame_count"] > 0
    assert body["frames_analyzed"] == 16
    assert len(body["windows"]) == 1

    probabilities = body["windows"][0]["probabilities"]
    assert set(probabilities) == {"NonViolence", "Violence"}
    assert abs(sum(probabilities.values()) - 1.0) < 1e-5
