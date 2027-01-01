import uuid

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.database import Base
from services.api import jobs
from services.api.main import app


client = TestClient(app)


def setup_test_database(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'jobs.db'}"
    )
    Base.metadata.create_all(engine)

    factory = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    monkeypatch.setattr(
        jobs,
        "get_session_factory",
        lambda: factory,
    )
    monkeypatch.setattr(
        jobs,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )
    monkeypatch.setattr(
        jobs,
        "MAX_UPLOAD_BYTES",
        1024,
    )

    return engine, factory


def test_upload_creates_and_enqueues_job(tmp_path, monkeypatch):
    engine, factory = setup_test_database(tmp_path, monkeypatch)

    enqueued = {}

    class FakeQueue:
        def enqueue(self, function, job_id_arg, **kwargs):
            enqueued["function"] = function
            enqueued["job_id"] = job_id_arg
            enqueued["kwargs"] = kwargs

    monkeypatch.setattr(
        jobs,
        "get_video_queue",
        lambda: FakeQueue(),
    )

    response = client.post(
        "/v1/videos/jobs",
        files={
            "file": (
                "sample.mp4",
                b"sample-video-content",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert enqueued["function"] == "services.worker.process_video_job"
    assert enqueued["job_id"] == body["job_id"]

    with factory() as session:
        from services.models import VideoJob

        job = session.get(VideoJob, uuid.UUID(body["job_id"]))
        assert job is not None
        assert job.status == "queued"
        assert job.file_size_bytes == len(b"sample-video-content")
        assert (jobs.UPLOAD_DIR / job.storage_key).is_file()

    engine.dispose()


def test_upload_rejects_unsupported_file(tmp_path, monkeypatch):
    engine, _ = setup_test_database(tmp_path, monkeypatch)

    response = client.post(
        "/v1/videos/jobs",
        files={
            "file": (
                "notes.txt",
                b"not a video",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415
    engine.dispose()


def test_upload_rejects_oversized_file(tmp_path, monkeypatch):
    engine, _ = setup_test_database(tmp_path, monkeypatch)

    response = client.post(
        "/v1/videos/jobs",
        files={
            "file": (
                "large.mp4",
                b"x" * 2048,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 413
    assert not list(jobs.UPLOAD_DIR.glob("*"))
    engine.dispose()


def test_queue_failure_marks_job_failed(tmp_path, monkeypatch):
    engine, factory = setup_test_database(tmp_path, monkeypatch)

    class BrokenQueue:
        def enqueue(self, *args, **kwargs):
            raise RuntimeError("Redis unavailable")

    monkeypatch.setattr(
        jobs,
        "get_video_queue",
        lambda: BrokenQueue(),
    )

    response = client.post(
        "/v1/videos/jobs",
        files={
            "file": (
                "sample.mp4",
                b"sample-video-content",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 503

    with factory() as session:
        from services.models import VideoJob

        job = session.query(VideoJob).one()
        assert job.status == "failed"
        assert job.error_code == "queue_enqueue_failed"

    assert not list(jobs.UPLOAD_DIR.glob("*"))
    engine.dispose()
