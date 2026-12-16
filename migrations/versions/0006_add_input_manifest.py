"""add input_manifest column to tasks"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Портативный sa.JSON (не JSONB) — schema совместима с SQLite (guard-тест).
    # Строго добавочная nullable-колонка: прежние задачи остаются валидными.
    op.add_column("tasks", sa.Column("input_manifest", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("tasks", "input_manifest")
