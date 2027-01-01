from fastapi.testclient import TestClient

from services.api.main import app, predictor

client = TestClient(app)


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
