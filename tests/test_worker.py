import uuid
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.database import Base
from services.models import VideoJob
from services import worker


def setup_worker_database(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'worker.db'}")
    Base.metadata.create_all(engine)

    factory = sessionmaker(bind=engine, expire_on_commit=False)

    monkeypatch.setattr(
        worker, "get_session_factory", lambda: factory
    )

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    monkeypatch.setattr(worker, "UPLOAD_DIR", upload_dir)

    return engine, factory, upload_dir


def create_job(factory, upload_dir, status="queued"):
    storage_key = f"{uuid.uuid4()}.mp4"
    video_path = upload_dir / storage_key
    video_path.write_bytes(b"test-video")

    job = VideoJob(
        original_filename="sample.mp4",
        storage_key=storage_key,
        content_type="video/mp4",
        file_size_bytes=10,
        status=status,
    )

    with factory() as session:
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = str(job.id)

    return job_id, video_path


def test_worker_completes_job(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(
        tmp_path, monkeypatch
    )

    job_id, video_path = create_job(factory, upload_dir)

    prediction = SimpleNamespace(
        start_frame=0,
        end_frame=150,
        probabilities={
            "NonViolence": 0.8,
            "Violence": 0.2,
        },
        predicted_class="NonViolence",
        video_frame_count=160,
        sampled_frame_count=16,
    )

    class FakePredictor:
        def predict_video(self, path):
            assert path == video_path
            return [prediction]

    monkeypatch.setattr(worker, "predictor", FakePredictor())

    response = worker.process_video_job(job_id)

    assert response["status"] == "completed"

    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))

        assert job.status == "completed"
        assert job.result["review_required"] is True
        assert job.result["frames_analyzed"] == 16
        assert job.result["windows"][0]["predicted_class"] == "NonViolence"
        assert job.attempt_count == 1
        assert job.finished_at is not None

    assert not video_path.exists()
    engine.dispose()


def test_worker_skips_duplicate_delivery(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(
        tmp_path, monkeypatch
    )

    job_id, video_path = create_job(factory, upload_dir)

    prediction_calls = []

    prediction = SimpleNamespace(
        start_frame=0,
        end_frame=150,
        probabilities={
            "NonViolence": 0.8,
            "Violence": 0.2,
        },
        predicted_class="NonViolence",
        video_frame_count=160,
        sampled_frame_count=16,
    )

    class FakePredictor:
        def predict_video(self, path):
            prediction_calls.append(path)
            return [prediction]

    monkeypatch.setattr(worker, "predictor", FakePredictor())

    first_response = worker.process_video_job(job_id)
    response = worker.process_video_job(job_id)

    assert first_response["status"] == "completed"
    assert len(prediction_calls) == 1

    assert response["status"] == "skipped"

    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))
        assert job.status == "completed"
        assert job.attempt_count == 1

    engine.dispose()


def test_worker_records_invalid_video(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(
        tmp_path, monkeypatch
    )

    job_id, video_path = create_job(factory, upload_dir)

    class FakePredictor:
        def predict_video(self, path):
            raise ValueError("Invalid video content.")

    monkeypatch.setattr(worker, "predictor", FakePredictor())

    response = worker.process_video_job(job_id)

    assert response["status"] == "failed"

    with factory() as session:
        job = session.get(VideoJob, uuid.UUID(job_id))
        assert job.status == "failed"
        assert job.error_code == "invalid_video"
        assert job.finished_at is not None

    assert not video_path.exists()
    engine.dispose()


def test_worker_handles_missing_upload(tmp_path, monkeypatch):
    engine, factory, upload_dir = setup_worker_database(
        tmp_path, monkeypatch
    )

    job = VideoJob(
        original_filename="missing.mp4",
        storage_key="missing.mp4",
        content_type="video/mp4",
        file_size_bytes=10,
        status="queued",
    )

    with factory() as session:
        session.add(job)
        session.commit()
        job_id = str(job.id)

    class FakePredictor:
        def predict_video(self, path):
            raise AssertionError("Missing upload must not run inference.")

    monkeypatch.setattr(worker, "predictor", FakePredictor())

    response = worker.process_video_job(job_id)

    assert response["error_code"] == "upload_missing"

    with factory() as session:
        saved_job = session.get(VideoJob, uuid.UUID(job_id))
        assert saved_job.status == "failed"
        assert saved_job.error_code == "upload_missing"

    engine.dispose()
