from alembic import op
import sqlalchemy as sa

revision = "0001_video_jobs_baseline"
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    op.create_table("video_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(20), server_default="queued", nullable=False),
        sa.Column("original_filename", sa.String(255), nullable=False),
        sa.Column("storage_key", sa.String(512), nullable=False),
        sa.Column("content_type", sa.String(100), nullable=True),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error_code", sa.String(100), nullable=True),
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("status IN ('queued', 'processing', 'completed', 'failed', 'cancelled')", name="ck_video_jobs_status"),
        sa.PrimaryKeyConstraint("id"))
    op.create_index("ix_video_jobs_status_created_at", "video_jobs", ["status", "created_at"])

def downgrade():
    op.drop_index("ix_video_jobs_status_created_at", table_name="video_jobs")
    op.drop_table("video_jobs")
