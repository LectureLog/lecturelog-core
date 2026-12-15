"""add token/daily budget columns and task reservations table"""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "quota_pacing_state",
        sa.Column("daily_day_key", sa.String(16), nullable=True),
    )
    op.add_column(
        "quota_pacing_state",
        sa.Column("daily_requests_used", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "quota_pacing_state",
        sa.Column("daily_provider_exhausted_until", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "quota_pacing_state",
        sa.Column("overload_failures", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "quota_pacing_state",
        sa.Column("overload_open_until", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "quota_pacing_state",
        sa.Column("probe_holder_id", sa.String(128), nullable=True),
    )
    op.add_column(
        "quota_pacing_state",
        sa.Column("probe_expires_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.add_column(
        "quota_permits",
        sa.Column("estimated_input_tokens", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "quota_permits",
        sa.Column("actual_input_tokens", sa.Integer(), nullable=True),
    )
    op.add_column(
        "quota_permits",
        sa.Column("reconciled_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "quota_permits",
        sa.Column("counted_in_daily", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.add_column(
        "quota_permits",
        sa.Column("is_probe", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "quota_permits",
        sa.Column("priority", sa.String(16), nullable=False, server_default="required"),
    )

    op.create_table(
        "quota_task_reservations",
        sa.Column("task_id", sa.String(64), primary_key=True),
        sa.Column("scope_key", sa.String(256), primary_key=True),
        sa.Column("project_group", sa.String(128), nullable=False),
        sa.Column("model_group", sa.String(128), nullable=False),
        sa.Column("day_key", sa.String(16), nullable=False),
        sa.Column("reserved_requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("reserved_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_quota_task_reservations_scope_day",
        "quota_task_reservations",
        ["scope_key", "day_key"],
    )


def downgrade() -> None:
    op.drop_index("ix_quota_task_reservations_scope_day", table_name="quota_task_reservations")
    op.drop_table("quota_task_reservations")

    op.drop_column("quota_permits", "priority")
    op.drop_column("quota_permits", "is_probe")
    op.drop_column("quota_permits", "counted_in_daily")
    op.drop_column("quota_permits", "reconciled_at")
    op.drop_column("quota_permits", "actual_input_tokens")
    op.drop_column("quota_permits", "estimated_input_tokens")

    op.drop_column("quota_pacing_state", "probe_expires_at")
    op.drop_column("quota_pacing_state", "probe_holder_id")
    op.drop_column("quota_pacing_state", "overload_open_until")
    op.drop_column("quota_pacing_state", "overload_failures")
    op.drop_column("quota_pacing_state", "daily_provider_exhausted_until")
    op.drop_column("quota_pacing_state", "daily_requests_used")
    op.drop_column("quota_pacing_state", "daily_day_key")
