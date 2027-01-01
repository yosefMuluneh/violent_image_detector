import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.database import Base
from services.models import OutboxEvent, VideoJob
from services import dispatcher


def setup_database(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'dispatcher.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(dispatcher, "get_session_factory", lambda: factory)
    return engine, factory


def make_job(factory, status="queued", attempt_count=0, heartbeat_at=None):
    job = VideoJob(
        original_filename="sample.mp4",
        storage_key=f"{uuid.uuid4()}.mp4",
        content_type="video/mp4",
        file_size_bytes=10,
        status=status,
        attempt_count=attempt_count,
        attempt_token=uuid.uuid4() if status == "processing" else None,
        heartbeat_at=heartbeat_at,
    )
    with factory() as session:
        session.add(job)
        session.commit()
        session.refresh(job)
        return job.id


def test_dispatcher_publishes_outbox_event_once(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)
    job_id = make_job(factory)
    event = OutboxEvent(job_id=job_id, event_type="video.process", payload={"job_id": str(job_id)})
    with factory() as session:
        session.add(event)
        session.commit()
        event_id = event.id

    enqueued = []

    class FakeQueue:
        def enqueue(self, function, job_arg, **kwargs):
            enqueued.append((function, job_arg, kwargs["job_id"]))

    monkeypatch.setattr(dispatcher, "get_video_queue", lambda: FakeQueue())
    assert dispatcher.dispatch_pending_events() == 1
    assert dispatcher.dispatch_pending_events() == 0
    assert len(enqueued) == 1
    assert enqueued[0] == ("services.worker.process_video_job", str(job_id), str(event_id))
    with factory() as session:
        saved = session.get(OutboxEvent, event_id)
        assert saved.delivered_at is not None
        assert saved.attempts == 1
    engine.dispose()


def test_dispatch_failure_uses_backoff(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)
    job_id = make_job(factory)
    event = OutboxEvent(job_id=job_id, event_type="video.process", payload={"job_id": str(job_id)})
    with factory() as session:
        session.add(event)
        session.commit()
        event_id = event.id

    class BrokenQueue:
        def enqueue(self, *args, **kwargs):
            raise ConnectionError("Redis unavailable")

    monkeypatch.setattr(dispatcher, "get_video_queue", lambda: BrokenQueue())
    assert dispatcher.dispatch_pending_events() == 0
    assert dispatcher.dispatch_pending_events() == 0
    with factory() as session:
        saved = session.get(OutboxEvent, event_id)
        assert saved.delivered_at is None
        assert saved.locked_until is not None
        assert saved.last_error == "ConnectionError"
        assert saved.attempts == 1
    engine.dispose()


def test_recovery_requeues_expired_lease_and_fences_old_token(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)
    stale_time = datetime.now(timezone.utc) - timedelta(minutes=10)
    job_id = make_job(factory, status="processing", attempt_count=1, heartbeat_at=stale_time)
    monkeypatch.setattr(dispatcher, "get_job_lease_seconds", lambda: 30)
    monkeypatch.setattr(dispatcher, "get_job_max_attempts", lambda: 3)

    assert dispatcher.recover_stale_jobs() == 1
    with factory() as session:
        job = session.get(VideoJob, job_id)
        assert job.status == "queued"
        assert job.attempt_token is None
        assert job.heartbeat_at is None
        assert session.query(OutboxEvent).filter_by(job_id=job_id).count() == 1
    engine.dispose()


def test_recovery_exhausts_attempt_budget(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)
    stale_time = datetime.now(timezone.utc) - timedelta(minutes=10)
    job_id = make_job(factory, status="processing", attempt_count=3, heartbeat_at=stale_time)
    monkeypatch.setattr(dispatcher, "get_job_lease_seconds", lambda: 30)
    monkeypatch.setattr(dispatcher, "get_job_max_attempts", lambda: 3)

    assert dispatcher.recover_stale_jobs() == 0
    with factory() as session:
        job = session.get(VideoJob, job_id)
        assert job.status == "failed"
        assert job.error_code == "worker_lease_expired"
    engine.dispose()


def test_orphan_cleanup_preserves_referenced_files(tmp_path, monkeypatch):
    engine, factory = setup_database(tmp_path, monkeypatch)
    referenced_key = f"{uuid.uuid4()}.mp4"
    job_id = make_job(factory)
    with factory() as session:
        job = session.get(VideoJob, job_id)
        job.storage_key = referenced_key
        session.commit()

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    referenced = upload_dir / referenced_key
    orphan = upload_dir / "orphan.mp4"
    referenced.write_bytes(b"referenced")
    orphan.write_bytes(b"orphan")
    old_time = datetime.now().timestamp() - 7200
    import os
    os.utime(orphan, (old_time, old_time))

    monkeypatch.setattr(dispatcher, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(dispatcher, "ORPHAN_GRACE_SECONDS", 60)
    assert dispatcher.cleanup_orphaned_uploads() == 1
    assert referenced.exists()
    assert not orphan.exists()
    engine.dispose()
