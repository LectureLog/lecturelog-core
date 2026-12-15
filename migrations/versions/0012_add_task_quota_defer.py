"""add task quota deferral columns and retry index"""

import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Строго добавочные колонки: старые задачи читаются без миграции данных,
    # а INSERT прежнего формата работает за счёт nullable/server_default.
    op.add_column("tasks", sa.Column("defer_reason", sa.String(64), nullable=True))
    op.add_column("tasks", sa.Column("deferred_quota_scope", sa.String(256), nullable=True))
    op.add_column("tasks", sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "tasks",
        sa.Column("defer_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "tasks",
        sa.Column("first_deferred_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "tasks",
        sa.Column("wait_deadline_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_tasks_status_next_retry_at",
        "tasks",
        ["status", "next_retry_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_tasks_status_next_retry_at", table_name="tasks")
    op.drop_column("tasks", "wait_deadline_at")
    op.drop_column("tasks", "first_deferred_at")
    op.drop_column("tasks", "defer_count")
    op.drop_column("tasks", "next_retry_at")
    op.drop_column("tasks", "deferred_quota_scope")
    op.drop_column("tasks", "defer_reason")
