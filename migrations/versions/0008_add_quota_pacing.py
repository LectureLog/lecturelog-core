"""add quota pacing state and permits tables"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "quota_pacing_state",
        sa.Column("scope_key", sa.String(256), primary_key=True),
        sa.Column("project_group", sa.String(128), nullable=False),
        sa.Column("model_group", sa.String(128), nullable=False),
        sa.Column("next_allowed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("blocked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("blocked_kind", sa.String(64), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_quota_pacing_state_project_model",
        "quota_pacing_state",
        ["project_group", "model_group"],
    )

    op.create_table(
        "quota_permits",
        sa.Column("permit_id", sa.String(64), primary_key=True),
        sa.Column("scope_key", sa.String(256), nullable=False),
        sa.Column("project_group", sa.String(128), nullable=False),
        sa.Column("model_group", sa.String(128), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("holder_id", sa.String(128), nullable=False),
        sa.Column("task_id", sa.String(64), nullable=True),
        sa.Column("stage", sa.String(64), nullable=True),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("outcome", sa.String(64), nullable=True),
    )
    op.create_index(
        "ix_quota_permits_scope_acquired_at",
        "quota_permits",
        ["scope_key", "acquired_at"],
    )
    op.create_index(
        "ix_quota_permits_active",
        "quota_permits",
        ["released_at", "expires_at"],
    )
    op.create_index(
        "ix_quota_permits_scope_active",
        "quota_permits",
        ["scope_key", "released_at", "expires_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_quota_permits_scope_active", table_name="quota_permits")
    op.drop_index("ix_quota_permits_active", table_name="quota_permits")
    op.drop_index("ix_quota_permits_scope_acquired_at", table_name="quota_permits")
    op.drop_table("quota_permits")

    op.drop_index("ix_quota_pacing_state_project_model", table_name="quota_pacing_state")
    op.drop_table("quota_pacing_state")
