from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from lecturelog.infrastructure.persistence.orm import (
    QuotaPacingStateRow,
    QuotaPermitRow,
    QuotaTaskReservationRow,
    TaskCheckpointRow,
    TaskRow,
)


def test_migration_creates_columns_matching_orm(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db}")
    cfg = Config("alembic.ini")
    command.upgrade(cfg, "head")

    engine = create_engine(f"sqlite:///{db}")
    inspector = inspect(engine)

    for row_cls in (
        TaskRow,
        QuotaPacingStateRow,
        QuotaPermitRow,
        QuotaTaskReservationRow,
        TaskCheckpointRow,
    ):
        table_name = row_cls.__tablename__
        cols = {c["name"] for c in inspector.get_columns(table_name)}
        orm_cols = {c.name for c in row_cls.__table__.columns}
        assert cols == orm_cols, table_name
        db_indexes = {idx["name"] for idx in inspector.get_indexes(table_name)}
        orm_indexes = {idx.name for idx in row_cls.__table__.indexes}
        assert orm_indexes <= db_indexes, table_name

    assert "ix_tasks_status_lease_expires_at" in {idx.name for idx in TaskRow.__table__.indexes}
    assert "ix_tasks_status_next_retry_at" in {idx.name for idx in TaskRow.__table__.indexes}
    assert "ix_quota_permits_scope_acquired_at" in {
        idx.name for idx in QuotaPermitRow.__table__.indexes
    }
    assert "ix_quota_permits_active" in {idx.name for idx in QuotaPermitRow.__table__.indexes}
    assert "ix_quota_permits_scope_active" in {idx.name for idx in QuotaPermitRow.__table__.indexes}
    assert "ix_quota_task_reservations_scope_day" in {
        idx.name for idx in QuotaTaskReservationRow.__table__.indexes
    }
