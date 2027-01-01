import uuid

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from services.database import Base
from services.api import jobs
from services.api.main import app
from services.models import OutboxEvent, VideoJob

client = TestClient(app)


def setup_test_database(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobs.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(jobs, "get_session_factory", lambda: factory)
    monkeypatch.setattr(jobs, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(jobs, "MAX_UPLOAD_BYTES", 1024)
    return engine, factory


def test_upload_persists_job_and_outbox_event_atomically(tmp_path, monkeypatch):
    engine, factory = setup_test_database(tmp_path, monkeypatch)
    response = client.post(
        "/v1/videos/jobs",
        files={"file": ("sample.mp4", b"sample-video-content", "video/mp4")},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(body["job_id"]))
        assert job is not None and job.status == "queued"
        assert job.file_size_bytes == len(b"sample-video-content")
        assert (jobs.UPLOAD_DIR / job.storage_key).is_file()
        event = session.query(OutboxEvent).filter_by(job_id=job.id).one()
        assert event.event_type == "video.process"
        assert event.payload == {"job_id": body["job_id"]}
        assert event.delivered_at is None
    engine.dispose()


def test_upload_rejects_unsupported_file(tmp_path, monkeypatch):
    engine, _ = setup_test_database(tmp_path, monkeypatch)
    response = client.post(
        "/v1/videos/jobs",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert response.status_code == 415
    engine.dispose()


def test_upload_rejects_oversized_file(tmp_path, monkeypatch):
    engine, _ = setup_test_database(tmp_path, monkeypatch)
    response = client.post(
        "/v1/videos/jobs",
        files={"file": ("large.mp4", b"x" * 2048, "video/mp4")},
    )
    assert response.status_code == 413
    assert not list(jobs.UPLOAD_DIR.glob("*"))
    engine.dispose()


def test_job_and_outbox_rollback_together_on_database_error(tmp_path, monkeypatch):
    engine, factory = setup_test_database(tmp_path, monkeypatch)
    real_factory = jobs.get_session_factory

    class FailingSession:
        def __init__(self):
            self.session = real_factory()()

        def __getattr__(self, name):
            return getattr(self.session, name)

        def commit(self):
            raise OperationalError("commit", {}, RuntimeError("database unavailable"))

        def rollback(self):
            self.session.rollback()

        def close(self):
            self.session.close()

    monkeypatch.setattr(jobs, "get_session_factory", lambda: lambda: FailingSession())
    response = client.post(
        "/v1/videos/jobs",
        files={"file": ("sample.mp4", b"sample-video-content", "video/mp4")},
    )
    assert response.status_code == 503
    with factory() as session:
        assert session.query(VideoJob).count() == 0
        assert session.query(OutboxEvent).count() == 0
    # Retain input on an ambiguous commit outcome; an orphan sweeper can reconcile it.
    assert len(list(jobs.UPLOAD_DIR.glob("*"))) == 1
    engine.dispose()
