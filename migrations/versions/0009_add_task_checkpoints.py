"""add checkpoints column to tasks"""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Портативный sa.JSON (не JSONB) — схема совместима с SQLite (guard-тест).
    # Строго добавочная nullable-колонка: старые задачи читаются без миграции данных.
    op.add_column("tasks", sa.Column("checkpoints", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("tasks", "checkpoints")
