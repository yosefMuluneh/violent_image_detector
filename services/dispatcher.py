"""Outbox publisher and stale-worker lease recovery process."""

from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rq.exceptions import DuplicateJobError
from sqlalchemy import or_, select, update

from services.config import get_job_lease_seconds, get_job_max_attempts
from services.database import get_session_factory
from services.models import OutboxEvent, VideoJob
from services.queue import get_video_queue

logger = logging.getLogger(__name__)
POLL_SECONDS = float(os.getenv("OUTBOX_POLL_SECONDS", "2"))
BATCH_SIZE = int(os.getenv("OUTBOX_BATCH_SIZE", "50"))
OUTBOX_LOCK_SECONDS = 60
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
ORPHAN_GRACE_SECONDS = int(os.getenv("ORPHAN_UPLOAD_GRACE_SECONDS", "86400"))


def recover_stale_jobs(limit: int = 100) -> int:
    """Requeue expired attempts atomically; attempt tokens fence stale workers."""
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=get_job_lease_seconds())
    recovered = 0
    with get_session_factory()() as session:
        stale = session.execute(
            select(VideoJob.id, VideoJob.attempt_token, VideoJob.attempt_count)
            .where(
                VideoJob.status == "processing",
                or_(VideoJob.heartbeat_at.is_(None), VideoJob.heartbeat_at < cutoff),
            )
            .limit(limit)
        ).all()

        for job_id, old_token, attempt_count in stale:
            ownership = (
                VideoJob.id == job_id,
                VideoJob.status == "processing",
                VideoJob.attempt_token == old_token,
                or_(VideoJob.heartbeat_at.is_(None), VideoJob.heartbeat_at < cutoff),
            )
            if attempt_count >= get_job_max_attempts():
                session.execute(
                    update(VideoJob)
                    .where(*ownership)
                    .values(
                        status="failed",
                        error_code="worker_lease_expired",
                        finished_at=now,
                        attempt_token=None,
                        heartbeat_at=None,
                        updated_at=now,
                    )
                )
                continue

            changed = session.execute(
                update(VideoJob)
                .where(*ownership)
                .values(
                    status="queued",
                    attempt_token=None,
                    heartbeat_at=None,
                    error_code=None,
                    finished_at=None,
                    updated_at=now,
                )
            )
            if changed.rowcount == 1:
                session.add(OutboxEvent(
                    job_id=job_id,
                    event_type="video.process",
                    payload={"job_id": str(job_id)},
                ))
                recovered += 1
        session.commit()
    return recovered


def dispatch_pending_events(limit: int = BATCH_SIZE) -> int:
    """Publish pending outbox events; duplicate Redis deliveries are harmless."""
    delivered = 0
    now = datetime.now(timezone.utc)
    with get_session_factory()() as session:
        pending_ids = session.execute(
            select(OutboxEvent.id)
            .where(
                OutboxEvent.delivered_at.is_(None),
                or_(OutboxEvent.locked_until.is_(None), OutboxEvent.locked_until < now),
            )
            .order_by(OutboxEvent.created_at)
            .limit(limit)
        ).scalars().all()

    for event_id in pending_ids:
        token = uuid.uuid4()
        claimed_at = datetime.now(timezone.utc)
        with get_session_factory()() as session:
            claim = session.execute(
                update(OutboxEvent)
                .where(
                    OutboxEvent.id == event_id,
                    OutboxEvent.delivered_at.is_(None),
                    or_(OutboxEvent.locked_until.is_(None), OutboxEvent.locked_until < claimed_at),
                )
                .values(
                    lock_token=token,
                    locked_until=claimed_at + timedelta(seconds=OUTBOX_LOCK_SECONDS),
                    attempts=OutboxEvent.attempts + 1,
                )
            )
            session.commit()
            if claim.rowcount != 1:
                continue

        try:
            with get_session_factory()() as session:
                event = session.get(OutboxEvent, event_id)
                if event is None or event.lock_token != token or event.delivered_at:
                    continue
                job_id = str(event.job_id)

            try:
                get_video_queue().enqueue(
                    "services.worker.process_video_job",
                    job_id,
                    job_id=str(event_id),
                    job_timeout=900,
                    result_ttl=86400,
                    failure_ttl=604800,
                )
            except DuplicateJobError:
                # The previous enqueue succeeded before its dispatcher crashed.
                pass

            with get_session_factory()() as session:
                session.execute(
                    update(OutboxEvent)
                    .where(OutboxEvent.id == event_id, OutboxEvent.lock_token == token)
                    .values(
                        delivered_at=datetime.now(timezone.utc),
                        lock_token=None,
                        locked_until=None,
                        last_error=None,
                    )
                )
                session.commit()
            delivered += 1
        except Exception as exc:
            logger.exception("Could not dispatch outbox event %s", event_id)
            with get_session_factory()() as session:
                event = session.get(OutboxEvent, event_id)
                if event is not None and event.lock_token == token:
                    delay = min(300, 2 ** min(event.attempts, 8))
                    session.execute(
                        update(OutboxEvent)
                        .where(OutboxEvent.id == event_id, OutboxEvent.lock_token == token)
                        .values(
                            lock_token=None,
                            locked_until=datetime.now(timezone.utc) + timedelta(seconds=delay),
                            # Never persist exception strings that may contain credentials.
                            last_error=type(exc).__name__[:500],
                        )
                    )
                    session.commit()
    return delivered


def cleanup_orphaned_uploads() -> int:
    """Remove unreferenced files only after a conservative grace period."""
    if not UPLOAD_DIR.exists():
        return 0
    cutoff = time.time() - ORPHAN_GRACE_SECONDS
    with get_session_factory()() as session:
        referenced = set(session.execute(select(VideoJob.storage_key)).scalars())
    removed = 0
    for path in UPLOAD_DIR.iterdir():
        try:
            if path.is_symlink() or not path.is_file() or path.name in referenced:
                continue
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            logger.exception("Could not inspect or remove orphan upload %s", path.name)
    return removed


def run_dispatcher() -> None:
    logger.info("Starting outbox dispatcher and stale-job recovery loop")
    next_cleanup = 0.0
    while True:
        try:
            recovered = recover_stale_jobs()
            delivered = dispatch_pending_events()
            removed = 0
            if time.monotonic() >= next_cleanup:
                removed = cleanup_orphaned_uploads()
                next_cleanup = time.monotonic() + 3600
            if recovered or delivered or removed:
                logger.info(
                    "Recovered %s jobs; dispatched %s events; removed %s orphan uploads",
                    recovered, delivered, removed,
                )
        except Exception:
            logger.exception("Dispatcher cycle failed")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    run_dispatcher()
