from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from lecturelog.infrastructure.persistence.orm import TaskRow


def test_migration_creates_columns_matching_orm(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db}")
    cfg = Config("alembic.ini")
    cfg.set_main_option("script_location", "migrations")
    command.upgrade(cfg, "head")

    engine = create_engine(f"sqlite:///{db}")
    inspector = inspect(engine)
    cols = {c["name"] for c in inspector.get_columns("tasks")}
    orm_cols = {c.name for c in TaskRow.__table__.columns}
    assert cols == orm_cols

    db_indexes = {idx["name"] for idx in inspector.get_indexes("tasks")}
    orm_indexes = {idx.name for idx in TaskRow.__table__.indexes}
    assert orm_indexes <= db_indexes
    assert "ix_tasks_status_lease_expires_at" in orm_indexes
