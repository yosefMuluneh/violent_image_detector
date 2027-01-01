import uuid

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.api import jobs
from services.api.main import app
from services.database import Base
from services.models import VideoJob

client = TestClient(app)


def setup_database(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'status.db'}")
    Base.metadata.create_all(engine)

    factory = sessionmaker(bind=engine, expire_on_commit=False)

    monkeypatch.setattr(
        jobs, "get_session_factory", lambda: factory
    )

    return engine, factory


def create_job(factory, status="queued", result=None, error_code=None):
    job = VideoJob(
        original_filename="sample.mp4",
        storage_key=f"{uuid.uuid4()}.mp4",
        content_type="video/mp4",
        file_size_bytes=1024,
        status=status,
        result=result,
        error_code=error_code,
    )

    with factory() as session:
        session.add(job)
        session.commit()
        session.refresh(job)
        return str(job.id)


def test_get_queued_job(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)
    job_id = create_job(factory)

    response = client.get(f"/v1/videos/jobs/{job_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == job_id
    assert body["status"] == "queued"
    assert body["result"] is None
    assert body["error_code"] is None
    assert body["created_at"] is not None

    engine.dispose()


def test_get_completed_job_returns_result(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)

    result = {
        "status": "completed",
        "review_required": True,
        "frames_analyzed": 16,
        "windows": [],
    }

    job_id = create_job(factory, status="completed", result=result)

    response = client.get(f"/v1/videos/jobs/{job_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["result"] == result
    assert body["error_code"] is None

    engine.dispose()


def test_get_failed_job_returns_safe_error_code(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)

    job_id = create_job(
        factory,
        status="failed",
        error_code="invalid_video",
    )

    response = client.get(f"/v1/videos/jobs/{job_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["error_code"] == "invalid_video"
    assert body["result"] is None

    engine.dispose()


def test_get_unknown_job_returns_404(tmp_path, monkeypatch):
    engine, _ = setup_database(tmp_path, monkeypatch)

    response = client.get(f"/v1/videos/jobs/{uuid.uuid4()}")

    assert response.status_code == 404

    engine.dispose()


def test_get_job_rejects_invalid_uuid():
    response = client.get("/v1/videos/jobs/not-a-uuid")

    assert response.status_code == 422
