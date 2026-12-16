"""add task ownership lease and lifecycle columns"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Строго добавочные колонки: старые завершённые и legacy-строки читаются без миграции данных,
    # а INSERT прежнего формата работает за счёт nullable/server_default.
    op.add_column("tasks", sa.Column("owner_id", sa.String(128), nullable=True))
    op.add_column(
        "tasks",
        sa.Column("lease_token", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("tasks", sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "tasks",
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("tasks", sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("tasks", sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(
        "ix_tasks_status_lease_expires_at",
        "tasks",
        ["status", "lease_expires_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_tasks_status_lease_expires_at", table_name="tasks")
    op.drop_column("tasks", "deleted_at")
    op.drop_column("tasks", "deadline_at")
    op.drop_column("tasks", "attempt_count")
    op.drop_column("tasks", "lease_expires_at")
    op.drop_column("tasks", "lease_token")
    op.drop_column("tasks", "owner_id")
