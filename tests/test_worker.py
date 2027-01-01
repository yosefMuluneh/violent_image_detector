import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.database import Base
from services.models import OutboxEvent, VideoJob
from services import worker


def setup_worker_database(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'worker.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(worker, "UPLOAD_DIR", upload_dir)
    return engine, factory, upload_dir


def create_job(factory, upload_dir, status="queued", attempt_count=0):
    storage_key = f"{uuid.uuid4()}.mp4"
    video_path = upload_dir / storage_key
    video_path.write_bytes(b"test-video")
    job = VideoJob(
        original_filename="sample.mp4",
        storage_key=storage_key,
        content_type="video/mp4",
        file_size_bytes=10,
        status=status,
        attempt_count=attempt_count,
    )
    with factory() as session:
        session.add(job)
        session.commit()
        session.refresh(job)
        return str(job.id), video_path


def prediction():
    return SimpleNamespace(
        start_frame=0,
        end_frame=150,
        probabilities={"NonViolence": 0.8, "Violence": 0.2},
        predicted_class="NonViolence",
        video_frame_count=160,
        sampled_frame_count=16,
    )


def test_worker_completes_job_and_cleans_upload(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(tmp_path, monkeypatch)
    job_id, video_path = create_job(factory, upload_dir)

    class FakePredictor:
        def predict_video(self, path):
            assert path == video_path
            return [prediction()]

    monkeypatch.setattr(worker, "predictor", FakePredictor())
    response = worker.process_video_job(job_id)

    assert response["status"] == "completed"
    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))
        assert job.status == "completed"
        assert job.result["review_required"] is True
        assert job.result["frames_analyzed"] == 16
        assert job.attempt_count == 1
        assert job.attempt_token is None
        assert job.finished_at is not None
    assert not video_path.exists()
    engine.dispose()


def test_worker_skips_duplicate_delivery(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(tmp_path, monkeypatch)
    job_id, _ = create_job(factory, upload_dir)
    calls = []

    class FakePredictor:
        def predict_video(self, path):
            calls.append(path)
            return [prediction()]

    monkeypatch.setattr(worker, "predictor", FakePredictor())
    assert worker.process_video_job(job_id)["status"] == "completed"
    assert worker.process_video_job(job_id)["status"] == "skipped"
    assert len(calls) == 1
    with factory() as session:
        assert session.get(VideoJob, uuid.UUID(job_id)).attempt_count == 1
    engine.dispose()


def test_invalid_video_is_terminal_and_upload_is_removed(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(tmp_path, monkeypatch)
    job_id, video_path = create_job(factory, upload_dir)

    class FakePredictor:
        def predict_video(self, path):
            raise ValueError("Invalid video content")

    monkeypatch.setattr(worker, "predictor", FakePredictor())
    response = worker.process_video_job(job_id)
    assert response["status"] == "failed"
    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))
        assert job.error_code == "invalid_video"
    assert not video_path.exists()
    engine.dispose()


def test_unexpected_failure_is_requeued_with_outbox_event(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(tmp_path, monkeypatch)
    job_id, video_path = create_job(factory, upload_dir)

    class FakePredictor:
        def predict_video(self, path):
            raise RuntimeError("temporary backend failure")

    monkeypatch.setattr(worker, "predictor", FakePredictor())
    response = worker.process_video_job(job_id)
    assert response["status"] == "retry_queued"
    assert video_path.exists()
    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))
        assert job.status == "queued"
        assert job.attempt_count == 1
        assert job.attempt_token is None
        event = session.query(OutboxEvent).filter_by(job_id=job.id).one()
        assert event.payload["job_id"] == job_id
    engine.dispose()


def test_retry_budget_exhaustion_marks_job_failed(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(tmp_path, monkeypatch)
    job_id, video_path = create_job(factory, upload_dir, attempt_count=2)
    monkeypatch.setattr(worker, "get_job_max_attempts", lambda: 3)

    class FakePredictor:
        def predict_video(self, path):
            raise RuntimeError("temporary backend failure")

    monkeypatch.setattr(worker, "predictor", FakePredictor())
    response = worker.process_video_job(job_id)
    assert response["status"] == "failed"
    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))
        assert job.error_code == "processing_failed"
        assert job.attempt_count == 3
    assert not video_path.exists()
    engine.dispose()


def test_worker_rejects_unsafe_storage_key(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(tmp_path, monkeypatch)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"do not delete")
    job = VideoJob(
        original_filename="unsafe.mp4",
        storage_key="../outside.mp4",
        content_type="video/mp4",
        file_size_bytes=10,
        status="queued",
    )
    with factory() as session:
        session.add(job)
        session.commit()
        job_id = str(job.id)
    response = worker.process_video_job(job_id)
    assert response["status"] == "failed"
    assert outside.exists()
    with factory() as session:
        assert session.get(VideoJob, uuid.UUID(job_id)).error_code == "invalid_storage_key"
    engine.dispose()
