from alembic import op
import sqlalchemy as sa

revision = "0002_outbox_worker_leases"
down_revision = "0001_video_jobs_baseline"
branch_labels = None
depends_on = None

def upgrade():
    op.add_column("video_jobs", sa.Column("attempt_token", sa.Uuid(), nullable=True))
    op.add_column("video_jobs", sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_video_jobs_processing_heartbeat", "video_jobs", ["status", "heartbeat_at"])
    op.create_table("outbox_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("event_type", sa.String(100), server_default="video.process", nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_error", sa.String(500), nullable=True),
        sa.Column("lock_token", sa.Uuid(), nullable=True),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["job_id"], ["video_jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"))
    op.create_index("ix_outbox_pending_created", "outbox_events", ["delivered_at", "created_at"])

def downgrade():
    op.drop_index("ix_outbox_pending_created", table_name="outbox_events")
    op.drop_table("outbox_events")
    op.drop_index("ix_video_jobs_processing_heartbeat", table_name="video_jobs")
    op.drop_column("video_jobs", "heartbeat_at")
    op.drop_column("video_jobs", "attempt_token")
