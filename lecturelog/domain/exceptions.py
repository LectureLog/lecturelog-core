from __future__ import annotations

from datetime import datetime
from enum import StrEnum


class DomainError(Exception):
    """Базовое доменное исключение."""


class TaskNotFound(DomainError):
    def __init__(self, task_id: str):
        super().__init__(f"Задача не найдена: {task_id}")
        self.task_id = task_id


class TaskOwnershipLost(DomainError):
    """Право владения задачей утрачено (удалена, истёк срок аренды или перехвачена)."""

    def __init__(self, task_id: str, owner_id: str | None = None, lease_token: int | None = None):
        super().__init__(
            f"Потеряно право владения задачей {task_id} "
            f"(owner={owner_id}, lease_token={lease_token})"
        )
        self.task_id = task_id
        self.owner_id = owner_id
        self.lease_token = lease_token


class ResultNotReady(DomainError):
    def __init__(self, task_id: str):
        super().__init__(f"Результат ещё не готов: {task_id}")
        self.task_id = task_id


class TranscribeFailed(DomainError):
    def __init__(self, detail: str):
        super().__init__(f"Транскрибация упала: {detail}")
        self.detail = detail


class InvalidFormat(DomainError):
    def __init__(self, allowed: list[str]):
        super().__init__(f"Недопустимый формат. Разрешены: {allowed}")
        self.allowed = allowed


class InvalidSlidesDocument(DomainError):
    """PDF/PPTX cannot be rendered atomically into a complete ordered deck."""

    def __init__(self, detail: str):
        super().__init__(f"Не удалось обработать документ со слайдами: {detail}")
        self.detail = detail


class InvalidSource(DomainError):
    def __init__(self, message: str = "Передайте ровно один источник: audio, video или video_url"):
        super().__init__(message)


class InputIntegrityError(DomainError):
    """Нарушение целостности зафиксированного входа (несовпадение SHA-256 или битый манифест)."""

    def __init__(self, detail: str):
        super().__init__(f"Нарушена целостность входа задачи: {detail}")
        self.detail = detail


class DurableInputPersistError(DomainError):
    """Сбой долговечного сохранения входов при приёме задачи."""

    def __init__(self, detail: str = "Не удалось сохранить входные материалы задачи"):
        super().__init__(detail)
        self.detail = detail


class LlmOutputError(DomainError):
    """Невалидный или оборванный ответ LLM (схема, JSON, пустой ответ, обрыв генерации)."""

    def __init__(self, detail: str, *, reason: str = "invalid_output"):
        super().__init__(detail)
        self.detail = detail
        self.reason = reason


class TaskDeferredForQuota(DomainError):
    """Внутренний сигнал атомарного перевода задачи в ожидание сброса дневной квоты (RPD)."""

    def __init__(
        self,
        task_id: str,
        *,
        reason: str,
        quota_scope: str | None = None,
        next_retry_at: datetime | None = None,
        defer_count: int = 0,
        wait_deadline_at: datetime | None = None,
    ):
        super().__init__(
            f"Задача {task_id} отложена до сброса квоты "
            f"(reason={reason}, scope={quota_scope}, next_retry_at={next_retry_at})"
        )
        self.task_id = task_id
        self.reason = reason
        self.quota_scope = quota_scope
        self.next_retry_at = next_retry_at
        self.defer_count = defer_count
        self.wait_deadline_at = wait_deadline_at


class LlmCallError(RuntimeError):
    """Типизированный отказ вызова LLM с явной причиной для вызывающей стадии."""

    def __init__(
        self,
        detail: str,
        *,
        outcome: str,
        attempts_used: int = 0,
        indeterminate: bool = False,
        tried_models: tuple[str, ...] = (),
        quota_kind: str | None = None,
        quota_scope: str | None = None,
        next_available_at: float | None = None,
        retry_after_s: float | None = None,
        rpd_deferrable: bool = False,
    ):
        super().__init__(detail)
        self.detail = detail
        self.outcome = outcome
        self.attempts_used = attempts_used
        self.indeterminate = indeterminate
        self.tried_models = tried_models
        self.quota_kind = quota_kind
        self.quota_scope = quota_scope
        self.next_available_at = next_available_at
        self.retry_after_s = retry_after_s
        self.rpd_deferrable = rpd_deferrable


class MediaIngestReason(StrEnum):
    NOT_FOUND = "not_found"
    AUTH_REQUIRED = "auth_required"
    RATE_LIMIT = "rate_limit"
    TOOL_MISSING = "tool_missing"
    LOCAL_IO = "local_io"
    EXTRACTOR = "extractor"
    INVALID_OUTPUT = "invalid_output"


class MediaIngestError(DomainError):
    """Безопасная публичная ошибка ingest с отдельной санитизированной диагностикой."""

    def __init__(
        self,
        *,
        source_kind: str,
        reason: MediaIngestReason,
        public_message: str,
        diagnostic: str = "",
    ):
        super().__init__(public_message)
        self.source_kind = source_kind
        self.reason = reason
        self.public_message = public_message
        self.diagnostic = diagnostic
