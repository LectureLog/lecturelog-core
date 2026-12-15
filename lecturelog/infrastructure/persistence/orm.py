from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, CheckConstraint, DateTime, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from lecturelog.domain.enums import ErrorCode, PipelineStage, TaskStatus
from lecturelog.domain.models import Task


def _as_utc(value: datetime | None) -> datetime | None:
    """Нормализовать naive-datetime (например из SQLite) в aware UTC."""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    pass


class TaskRow(Base):
    __tablename__ = "tasks"

    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_kind: Mapped[str] = mapped_column(String(32))
    # Ключ исходника в MinIO для последующей чистки при DELETE; NULL для не-s3 источников.
    source_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(String(32))
    stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(String, nullable=True)
    # Машинный код ошибки; портативный String(32), не нативный enum — guard-тест на SQLite.
    error_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    result_path: Mapped[str | None] = mapped_column(String, nullable=True)
    # Портативный JSON (а не JSONB) — guard-тест строит схему на SQLite.
    usage: Mapped[dict] = mapped_column(JSON, default=dict)
    # Версионированный манифест долговечных входов (nullable для совместимости со старыми строками).
    input_manifest: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    # Поля исключительного владения и жизненного цикла задачи (добавочная миграция 0007).
    owner_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_token: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    deadline_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_tasks_status_lease_expires_at", "status", "lease_expires_at"),)


class YoutubeCookieRow(Base):
    """Singleton-строка с cookies.txt для yt-dlp. id зафиксирован = 1."""

    __tablename__ = "youtube_cookies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    content: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (CheckConstraint("id = 1", name="ck_youtube_cookies_singleton"),)


def task_to_row(task: Task) -> TaskRow:
    return TaskRow(
        task_id=task.task_id,
        source_kind=task.source_kind,
        source_key=task.source_key,
        status=task.status.value,
        stage=task.stage.value if task.stage else None,
        progress_pct=task.progress_pct,
        error=task.error,
        error_code=task.error_code.value if task.error_code else None,
        result_path=task.result_path,
        usage=task.usage,
        input_manifest=task.input_manifest,
        owner_id=task.owner_id,
        lease_token=task.lease_token,
        lease_expires_at=_as_utc(task.lease_expires_at),
        attempt_count=task.attempt_count,
        deadline_at=_as_utc(task.deadline_at),
        deleted_at=_as_utc(task.deleted_at),
        created_at=_as_utc(task.created_at) or datetime.now(tz=UTC),
        updated_at=_as_utc(task.updated_at) or datetime.now(tz=UTC),
    )


def row_to_task(row: TaskRow) -> Task:
    return Task(
        task_id=row.task_id,
        source_kind=row.source_kind,
        source_key=row.source_key,
        status=TaskStatus(row.status),
        stage=PipelineStage(row.stage) if row.stage else None,
        progress_pct=row.progress_pct,
        error=row.error,
        error_code=ErrorCode(row.error_code) if row.error_code else None,
        result_path=row.result_path,
        usage=row.usage or {},
        input_manifest=row.input_manifest,
        owner_id=row.owner_id,
        lease_token=row.lease_token or 0,
        lease_expires_at=_as_utc(row.lease_expires_at),
        attempt_count=row.attempt_count or 0,
        deadline_at=_as_utc(row.deadline_at),
        deleted_at=_as_utc(row.deleted_at),
        created_at=_as_utc(row.created_at) or datetime.now(tz=UTC),
        updated_at=_as_utc(row.updated_at) or datetime.now(tz=UTC),
    )
