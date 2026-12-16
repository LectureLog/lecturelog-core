from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    false,
    true,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from lecturelog.domain.checkpoints import TaskCheckpoint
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
    # Версионированный реестр чекпоинтов транскрипта и плана (добавочная миграция 0010).
    checkpoints: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    # Поля исключительного владения и жизненного цикла задачи (добавочная миграция 0007).
    owner_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_token: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    deadline_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Поля ожидания сброса дневной квоты RPD (добавочная миграция 0012).
    defer_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    deferred_quota_scope: Mapped[str | None] = mapped_column(String(256), nullable=True)
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    defer_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    first_deferred_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    wait_deadline_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index("ix_tasks_status_lease_expires_at", "status", "lease_expires_at"),
        Index("ix_tasks_status_next_retry_at", "status", "next_retry_at"),
    )


class YoutubeCookieRow(Base):
    """Singleton-строка с cookies.txt для yt-dlp. id зафиксирован = 1."""

    __tablename__ = "youtube_cookies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    content: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (CheckConstraint("id = 1", name="ck_youtube_cookies_singleton"),)


class QuotaPacingStateRow(Base):
    """Состояние темпа, бюджета и блокировок для области квоты (project_group, model_group)."""

    __tablename__ = "quota_pacing_state"

    scope_key: Mapped[str] = mapped_column(String(256), primary_key=True)
    project_group: Mapped[str] = mapped_column(String(128))
    model_group: Mapped[str] = mapped_column(String(128))
    next_allowed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    blocked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    blocked_kind: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Суточный бюджет (America/Los_Angeles) и персистентная проба восстановления после 503.
    daily_day_key: Mapped[str | None] = mapped_column(String(16), nullable=True)
    daily_requests_used: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    daily_provider_exhausted_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    overload_failures: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    overload_open_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    probe_holder_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    probe_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_quota_pacing_state_project_model", "project_group", "model_group"),)


class QuotaPermitRow(Base):
    """Временное разрешение на отправку HTTP-запроса и запись в окнах RPM/TPM."""

    __tablename__ = "quota_permits"

    permit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    scope_key: Mapped[str] = mapped_column(String(256))
    project_group: Mapped[str] = mapped_column(String(128))
    model_group: Mapped[str] = mapped_column(String(128))
    model: Mapped[str] = mapped_column(String(128))
    holder_id: Mapped[str] = mapped_column(String(128))
    task_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    outcome: Mapped[str | None] = mapped_column(String(64), nullable=True)
    estimated_input_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    actual_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reconciled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    counted_in_daily: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    is_probe: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    priority: Mapped[str] = mapped_column(String(16), default="required", server_default="required")

    __table_args__ = (
        Index("ix_quota_permits_scope_acquired_at", "scope_key", "acquired_at"),
        Index("ix_quota_permits_active", "released_at", "expires_at"),
        Index("ix_quota_permits_scope_active", "scope_key", "released_at", "expires_at"),
    )


class QuotaTaskReservationRow(Base):
    """Резерв обязательных суточных запросов начатой лекции в области квоты."""

    __tablename__ = "quota_task_reservations"

    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    scope_key: Mapped[str] = mapped_column(String(256), primary_key=True)
    project_group: Mapped[str] = mapped_column(String(128))
    model_group: Mapped[str] = mapped_column(String(128))
    day_key: Mapped[str] = mapped_column(String(16))
    reserved_requests: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    reserved_input_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_quota_task_reservations_scope_day", "scope_key", "day_key"),)


class TaskCheckpointRow(Base):
    """Контрольная точка единицы работы задачи (добавочная миграция 0010)."""

    __tablename__ = "task_checkpoints"

    task_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("tasks.task_id", ondelete="CASCADE"), primary_key=True
    )
    stage: Mapped[str] = mapped_column(String(64), primary_key=True)
    unit_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    schema_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    fingerprint: Mapped[str] = mapped_column(String(64))
    artifact_key: Mapped[str] = mapped_column(String(1024))
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    artifact_size_bytes: Mapped[int] = mapped_column(Integer)
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    effort: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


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
        checkpoints=task.checkpoints,
        owner_id=task.owner_id,
        lease_token=task.lease_token,
        lease_expires_at=_as_utc(task.lease_expires_at),
        attempt_count=task.attempt_count,
        deadline_at=_as_utc(task.deadline_at),
        defer_reason=task.defer_reason,
        deferred_quota_scope=task.deferred_quota_scope,
        next_retry_at=_as_utc(task.next_retry_at),
        defer_count=task.defer_count,
        first_deferred_at=_as_utc(task.first_deferred_at),
        wait_deadline_at=_as_utc(task.wait_deadline_at),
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
        checkpoints=row.checkpoints,
        owner_id=row.owner_id,
        lease_token=row.lease_token or 0,
        lease_expires_at=_as_utc(row.lease_expires_at),
        attempt_count=row.attempt_count or 0,
        deadline_at=_as_utc(row.deadline_at),
        defer_reason=row.defer_reason,
        deferred_quota_scope=row.deferred_quota_scope,
        next_retry_at=_as_utc(row.next_retry_at),
        defer_count=row.defer_count or 0,
        first_deferred_at=_as_utc(row.first_deferred_at),
        wait_deadline_at=_as_utc(row.wait_deadline_at),
        deleted_at=_as_utc(row.deleted_at),
        created_at=_as_utc(row.created_at) or datetime.now(tz=UTC),
        updated_at=_as_utc(row.updated_at) or datetime.now(tz=UTC),
    )


def checkpoint_to_row(cp: TaskCheckpoint) -> TaskCheckpointRow:
    return TaskCheckpointRow(
        task_id=cp.task_id,
        stage=cp.stage,
        unit_key=cp.unit_key,
        schema_version=cp.schema_version,
        fingerprint=cp.fingerprint,
        artifact_key=cp.artifact_key,
        artifact_sha256=cp.artifact_sha256,
        artifact_size_bytes=cp.artifact_size_bytes,
        model=cp.model,
        effort=cp.effort,
        created_at=_as_utc(cp.created_at) or datetime.now(tz=UTC),
        updated_at=_as_utc(cp.updated_at) or datetime.now(tz=UTC),
    )


def row_to_checkpoint(row: TaskCheckpointRow) -> TaskCheckpoint:
    return TaskCheckpoint(
        task_id=row.task_id,
        stage=row.stage,
        unit_key=row.unit_key,
        schema_version=row.schema_version,
        fingerprint=row.fingerprint,
        artifact_key=row.artifact_key,
        artifact_sha256=row.artifact_sha256,
        artifact_size_bytes=row.artifact_size_bytes,
        model=row.model,
        effort=row.effort,
        created_at=_as_utc(row.created_at) or datetime.now(tz=UTC),
        updated_at=_as_utc(row.updated_at) or datetime.now(tz=UTC),
    )
