import uuid

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.database import Base
from services.models import VideoJob


def test_video_job_can_be_created():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    Session = sessionmaker(bind=engine)

    with Session() as session:
        job = VideoJob(
            original_filename="sample.mp4",
            storage_key="uploads/sample.mp4",
            content_type="video/mp4",
            file_size_bytes=1024,
        )

        session.add(job)
        session.commit()
        session.refresh(job)

        assert isinstance(job.id, uuid.UUID)
        assert job.status == "queued"
        assert job.original_filename == "sample.mp4"
        assert job.file_size_bytes == 1024
        assert job.result is None

    engine.dispose()


def test_video_job_rejects_invalid_status():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    Session = sessionmaker(bind=engine)

    with Session() as session:
        job = VideoJob(
            status="invalid",
            original_filename="sample.mp4",
            storage_key="uploads/sample.mp4",
            file_size_bytes=1024,
        )

        session.add(job)

        try:
            session.commit()
            assert False, "Invalid job status should be rejected."
        except Exception:
            session.rollback()

    engine.dispose()
