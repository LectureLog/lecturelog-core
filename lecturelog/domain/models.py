from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from lecturelog.domain.enums import ErrorCode, PipelineStage, TaskStatus


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


@dataclass(frozen=True)
class TaskLease:
    """Токен исключительного владения задачей для защиты записей (fencing)."""

    task_id: str
    owner_id: str
    lease_token: int
    lease_expires_at: datetime
    attempt_count: int = 1
    deadline_at: datetime | None = None


class Section(BaseModel):
    title: str
    start: str
    end: str
    content: str
    slide_indices: list[int] = Field(default_factory=list)


class Topic(BaseModel):
    title: str
    start: str
    end: str
    sections: list[Section] = Field(default_factory=list)
    slide_indices: list[int] = Field(default_factory=list)


class Task(BaseModel):
    task_id: str
    source_kind: str
    # Ключ исходника в MinIO (uploads/<uuid>/<file>) для s3_object-источника.
    # Сохраняется при создании задачи, чтобы DELETE мог удалить исходник.
    # Для остальных kind (audio/video/video_url) — None.
    source_key: str | None = None
    status: TaskStatus = TaskStatus.PENDING
    stage: PipelineStage | None = None
    progress_pct: int = 0
    error: str | None = None
    # Машинный код ошибки (классифицируется при переходе в FAILED). None — нет ошибки.
    error_code: ErrorCode | None = None
    result_path: str | None = None
    usage: dict = Field(default_factory=dict)
    # Версионированный манифест долговечных входов задачи (None для прежних задач).
    input_manifest: dict | None = None
    # Версионированный реестр чекпоинтов промежуточных результатов текущей задачи.
    checkpoints: dict | None = None
    # Механизм исключительного владения (lease + fencing token + общий бюджет жизни).
    owner_id: str | None = None
    lease_token: int = 0
    lease_expires_at: datetime | None = None
    attempt_count: int = 0
    deadline_at: datetime | None = None
    # Поля долговечного ожидания сброса дневной квоты (RPD).
    defer_reason: str | None = None
    deferred_quota_scope: str | None = None
    next_retry_at: datetime | None = None
    defer_count: int = 0
    first_deferred_at: datetime | None = None
    wait_deadline_at: datetime | None = None
    deleted_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
