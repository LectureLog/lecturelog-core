from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import String, and_, case, cast, func, or_, select, text
from sqlalchemy import delete as sa_delete
from sqlalchemy import update as sa_update
from sqlalchemy.ext.asyncio import async_sessionmaker

from lecturelog.domain.checkpoints import TaskCheckpoint
from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.models import Task
from lecturelog.domain.ports import TaskRepository
from lecturelog.infrastructure.persistence.orm import (
    TaskCheckpointRow,
    TaskRow,
    _as_utc,
    checkpoint_to_row,
    row_to_checkpoint,
    row_to_task,
    task_to_row,
)

_TERMINAL_VALUES = (
    TaskStatus.DONE.value,
    TaskStatus.FAILED.value,
    TaskStatus.INTERRUPTED.value,
)
# Транзакционный advisory lock на PostgreSQL для разведения одновременных пробуждений WAITING_QUOTA.
_QUOTA_WAKEUP_ADVISORY_LOCK_KEY = 0x4C4C_5157_5550_0001
# Старые строки до 0007 могли хранить input_manifest=None как SQL NULL или JSON 'null'.
_MANIFEST_MISSING = or_(
    TaskRow.input_manifest.is_(None),
    cast(TaskRow.input_manifest, String) == "null",
)
_MANIFEST_PRESENT = and_(
    TaskRow.input_manifest.is_not(None),
    cast(TaskRow.input_manifest, String) != "null",
)


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _lease_free_clause(now: datetime):
    return or_(
        TaskRow.owner_id.is_(None),
        TaskRow.lease_expires_at.is_(None),
        TaskRow.lease_expires_at <= now,
    )


class PostgresTaskRepository(TaskRepository):
    def __init__(self, session_factory: async_sessionmaker):
        self._session_factory = session_factory

    async def create(self, task: Task) -> None:
        async with self._session_factory() as session:
            session.add(task_to_row(task))
            await session.commit()

    async def get(self, task_id: str) -> Task | None:
        async with self._session_factory() as session:
            row = await session.get(TaskRow, task_id)
            if row is None or row.deleted_at is not None:
                return None
            return row_to_task(row)

    async def update(self, task: Task) -> None:
        # Атомарное обновление исключает StaleDataError при гонке с DELETE и никогда не
        # воскрешает удалённую или помеченную на удаление строку.
        fresh = task_to_row(task)
        values: dict[str, object] = {
            "source_kind": fresh.source_kind,
            "source_key": fresh.source_key,
            "status": fresh.status,
            "stage": fresh.stage,
            "progress_pct": fresh.progress_pct,
            "error": fresh.error,
            "error_code": fresh.error_code,
            "result_path": fresh.result_path,
            "usage": fresh.usage,
            "input_manifest": fresh.input_manifest,
            "checkpoints": fresh.checkpoints,
            "created_at": fresh.created_at,
            "updated_at": fresh.updated_at,
        }
        if task.status == TaskStatus.DONE:
            values["defer_reason"] = None
            values["deferred_quota_scope"] = None
            values["next_retry_at"] = None
        async with self._session_factory() as session:
            await session.execute(
                sa_update(TaskRow)
                .where(
                    TaskRow.task_id == task.task_id,
                    TaskRow.deleted_at.is_(None),
                )
                .values(**values)
            )
            await session.commit()

    async def try_claim(
        self,
        task_id: str,
        owner_id: str,
        lease_duration: timedelta,
        *,
        now: datetime | None = None,
        default_deadline: timedelta | None = None,
    ) -> Task | None:
        current = _as_utc(now) or _utcnow()
        expires_at = current + lease_duration
        default_deadline_at = current + default_deadline if default_deadline is not None else None
        lease_free = _lease_free_clause(current)
        claimable = or_(
            and_(TaskRow.status == TaskStatus.PENDING.value, lease_free),
            and_(
                TaskRow.status == TaskStatus.PROCESSING.value,
                _MANIFEST_PRESENT,
                lease_free,
            ),
        )
        values: dict[str, object] = {
            "status": TaskStatus.PROCESSING.value,
            "owner_id": owner_id,
            "lease_token": func.coalesce(TaskRow.lease_token, 0) + 1,
            "lease_expires_at": expires_at,
            "attempt_count": func.coalesce(TaskRow.attempt_count, 0) + 1,
            "updated_at": current,
        }
        if default_deadline_at is not None:
            values["deadline_at"] = case(
                (TaskRow.deadline_at.is_(None), default_deadline_at),
                else_=TaskRow.deadline_at,
            )

        async with self._session_factory() as session:
            stmt = (
                sa_update(TaskRow)
                .where(
                    TaskRow.task_id == task_id,
                    TaskRow.deleted_at.is_(None),
                    claimable,
                )
                .values(**values)
                .returning(TaskRow)
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            await session.commit()
            return row_to_task(row) if row is not None else None

    async def claim_next_recoverable(
        self,
        owner_id: str,
        lease_duration: timedelta,
        *,
        now: datetime | None = None,
        default_deadline: timedelta | None = None,
        wakeup_stagger: timedelta | None = None,
    ) -> Task | None:
        current = _as_utc(now) or _utcnow()
        expires_at = current + lease_duration
        default_deadline_at = current + default_deadline if default_deadline is not None else None
        lease_free = _lease_free_clause(current)
        waiting_quota_ready = and_(
            TaskRow.status == TaskStatus.WAITING_QUOTA.value,
            or_(
                and_(
                    TaskRow.next_retry_at.is_not(None),
                    TaskRow.next_retry_at <= current,
                ),
                and_(
                    TaskRow.wait_deadline_at.is_not(None),
                    TaskRow.wait_deadline_at <= current,
                ),
            ),
        )
        recoverable_predicate = and_(
            TaskRow.deleted_at.is_(None),
            _MANIFEST_PRESENT,
            lease_free,
            or_(
                TaskRow.status.in_((TaskStatus.PENDING.value, TaskStatus.PROCESSING.value)),
                waiting_quota_ready,
            ),
        )
        values: dict[str, object] = {
            "status": TaskStatus.PROCESSING.value,
            "owner_id": owner_id,
            "lease_token": func.coalesce(TaskRow.lease_token, 0) + 1,
            "lease_expires_at": expires_at,
            "attempt_count": func.coalesce(TaskRow.attempt_count, 0) + 1,
            "updated_at": current,
        }
        if default_deadline_at is not None:
            values["deadline_at"] = case(
                (TaskRow.deadline_at.is_(None), default_deadline_at),
                else_=TaskRow.deadline_at,
            )

        stagger_active = wakeup_stagger is not None and wakeup_stagger > timedelta(0)
        async with self._session_factory() as session:
            if stagger_active:
                bind = session.get_bind()
                if bind is not None and bind.dialect.name == "postgresql":
                    # Сериализуем пробуждение WAITING_QUOTA между воркерами, чтобы при сбросе RPD
                    # остальные готовые задачи получили сдвинутый next_retry_at до чужого SELECT.
                    await session.execute(
                        text("SELECT pg_advisory_xact_lock(:key)"),
                        {"key": _QUOTA_WAKEUP_ADVISORY_LOCK_KEY},
                    )
            # На PostgreSQL FOR UPDATE SKIP LOCKED исключает конкурентный выбор одной строки
            # несколькими воркерами; предикат повторно проверяется в UPDATE.
            candidate_stmt = (
                select(TaskRow.task_id, TaskRow.status, TaskRow.wait_deadline_at)
                .where(recoverable_predicate)
                .order_by(TaskRow.created_at.asc(), TaskRow.task_id.asc())
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            candidate_row = (await session.execute(candidate_stmt)).one_or_none()
            if candidate_row is None:
                await session.rollback()
                return None
            candidate_id, candidate_status, candidate_wait_deadline = candidate_row

            update_stmt = (
                sa_update(TaskRow)
                .where(TaskRow.task_id == candidate_id, recoverable_predicate)
                .values(**values)
                .returning(TaskRow)
            )
            row = (await session.execute(update_stmt)).scalar_one_or_none()
            if (
                row is not None
                and stagger_active
                and wakeup_stagger is not None
                and candidate_status == TaskStatus.WAITING_QUOTA.value
            ):
                wait_deadline_utc = _as_utc(candidate_wait_deadline)
                if wait_deadline_utc is None or wait_deadline_utc > current:
                    next_window = current + wakeup_stagger
                    await session.execute(
                        sa_update(TaskRow)
                        .where(
                            TaskRow.task_id != candidate_id,
                            TaskRow.deleted_at.is_(None),
                            TaskRow.status == TaskStatus.WAITING_QUOTA.value,
                            TaskRow.next_retry_at.is_not(None),
                            TaskRow.next_retry_at < next_window,
                            or_(
                                TaskRow.wait_deadline_at.is_(None),
                                TaskRow.wait_deadline_at > current,
                            ),
                        )
                        .values(next_retry_at=next_window, updated_at=current)
                    )
            await session.commit()
            return row_to_task(row) if row is not None else None

    async def renew_lease(
        self,
        task_id: str,
        owner_id: str,
        lease_token: int,
        lease_duration: timedelta,
        *,
        now: datetime | None = None,
    ) -> datetime | None:
        current = _as_utc(now) or _utcnow()
        expires_at = current + lease_duration
        async with self._session_factory() as session:
            result = await session.execute(
                sa_update(TaskRow)
                .where(
                    TaskRow.task_id == task_id,
                    TaskRow.deleted_at.is_(None),
                    TaskRow.status == TaskStatus.PROCESSING.value,
                    TaskRow.owner_id == owner_id,
                    TaskRow.lease_token == lease_token,
                    TaskRow.lease_expires_at.is_not(None),
                    TaskRow.lease_expires_at > current,
                )
                .values(lease_expires_at=expires_at, updated_at=current)
            )
            await session.commit()
            if (result.rowcount or 0) != 1:
                return None
            return expires_at

    async def is_lease_active(
        self,
        task_id: str,
        *,
        owner_id: str,
        lease_token: int,
        now: datetime | None = None,
    ) -> bool:
        current = _as_utc(now) or _utcnow()
        async with self._session_factory() as session:
            stmt = select(TaskRow.task_id).where(
                TaskRow.task_id == task_id,
                TaskRow.deleted_at.is_(None),
                TaskRow.status == TaskStatus.PROCESSING.value,
                TaskRow.owner_id == owner_id,
                TaskRow.lease_token == lease_token,
                TaskRow.lease_expires_at.is_not(None),
                TaskRow.lease_expires_at > current,
            )
            return (await session.execute(stmt)).scalar_one_or_none() is not None

    async def update_fenced(
        self,
        task: Task,
        *,
        owner_id: str,
        lease_token: int,
        now: datetime | None = None,
    ) -> bool:
        current = _as_utc(now) or _utcnow()
        is_terminal = task.status.value in _TERMINAL_VALUES
        values: dict[str, object] = {
            "status": task.status.value,
            "stage": task.stage.value if task.stage else None,
            # Повторное выполнение не уменьшает видимый прогресс задачи.
            "progress_pct": case(
                (TaskRow.progress_pct > task.progress_pct, TaskRow.progress_pct),
                else_=task.progress_pct,
            ),
            "error": task.error,
            "error_code": task.error_code.value if task.error_code else None,
            "result_path": task.result_path,
            "usage": task.usage,
            "input_manifest": task.input_manifest,
            "checkpoints": task.checkpoints,
            "updated_at": current,
        }
        if is_terminal:
            values["owner_id"] = None
            values["lease_expires_at"] = None
        if task.status == TaskStatus.DONE:
            values["defer_reason"] = None
            values["deferred_quota_scope"] = None
            values["next_retry_at"] = None
        if task.status == TaskStatus.FAILED:
            values["result_path"] = None

        async with self._session_factory() as session:
            result = await session.execute(
                sa_update(TaskRow)
                .where(
                    TaskRow.task_id == task.task_id,
                    TaskRow.deleted_at.is_(None),
                    TaskRow.status.not_in(_TERMINAL_VALUES),
                    TaskRow.owner_id == owner_id,
                    TaskRow.lease_token == lease_token,
                    TaskRow.lease_expires_at.is_not(None),
                    TaskRow.lease_expires_at > current,
                )
                .values(**values)
            )
            await session.commit()
            return (result.rowcount or 0) == 1

    async def defer_for_quota_fenced(
        self,
        task: Task,
        *,
        owner_id: str | None,
        lease_token: int | None,
        reason: str,
        quota_scope: str | None,
        next_retry_at: datetime,
        wait_deadline_duration: timedelta,
        now: datetime | None = None,
    ) -> Task | None:
        current = _as_utc(now) or _utcnow()
        retry_at = _as_utc(next_retry_at)
        default_wait_deadline = current + wait_deadline_duration
        effective_wait_deadline = case(
            (TaskRow.wait_deadline_at.is_(None), default_wait_deadline),
            else_=TaskRow.wait_deadline_at,
        )
        where_clauses = [
            TaskRow.task_id == task.task_id,
            TaskRow.deleted_at.is_(None),
            TaskRow.status.not_in(_TERMINAL_VALUES),
        ]
        if owner_id is not None or lease_token is not None:
            where_clauses.extend(
                [
                    TaskRow.owner_id == owner_id,
                    TaskRow.lease_token == lease_token,
                    TaskRow.lease_expires_at.is_not(None),
                    TaskRow.lease_expires_at > current,
                ]
            )
        values: dict[str, object] = {
            "status": TaskStatus.WAITING_QUOTA.value,
            "stage": task.stage.value if task.stage else None,
            "progress_pct": case(
                (TaskRow.progress_pct > task.progress_pct, TaskRow.progress_pct),
                else_=task.progress_pct,
            ),
            "error": None,
            "error_code": None,
            "result_path": None,
            "usage": task.usage,
            "input_manifest": task.input_manifest,
            "checkpoints": task.checkpoints,
            "owner_id": None,
            "lease_expires_at": None,
            "defer_reason": reason,
            "deferred_quota_scope": quota_scope,
            "next_retry_at": retry_at,
            "defer_count": func.coalesce(TaskRow.defer_count, 0) + 1,
            "first_deferred_at": case(
                (TaskRow.first_deferred_at.is_(None), current),
                else_=TaskRow.first_deferred_at,
            ),
            "wait_deadline_at": effective_wait_deadline,
            # Продлеваем общий deadline_at не ниже wait_deadline_at, чтобы общий тайм-аут
            # не перебивал предел ожидания квоты кодом INTERNAL.
            "deadline_at": case(
                (TaskRow.deadline_at.is_(None), effective_wait_deadline),
                (TaskRow.deadline_at < effective_wait_deadline, effective_wait_deadline),
                else_=TaskRow.deadline_at,
            ),
            "updated_at": current,
        }
        async with self._session_factory() as session:
            stmt = sa_update(TaskRow).where(*where_clauses).values(**values).returning(TaskRow)
            row = (await session.execute(stmt)).scalar_one_or_none()
            await session.commit()
            return row_to_task(row) if row is not None else None

    async def retry_failed_task(
        self,
        task_id: str,
        *,
        now: datetime | None = None,
        default_deadline: timedelta | None = None,
    ) -> Task | None:
        current = _as_utc(now) or _utcnow()
        fresh_deadline_at = current + default_deadline if default_deadline is not None else None
        lease_free = _lease_free_clause(current)
        retryable_predicate = and_(
            TaskRow.task_id == task_id,
            TaskRow.deleted_at.is_(None),
            TaskRow.status == TaskStatus.FAILED.value,
            _MANIFEST_PRESENT,
            lease_free,
        )
        async with self._session_factory() as session:
            existing = (
                await session.execute(select(TaskRow).where(retryable_predicate).with_for_update())
            ).scalar_one_or_none()
            if existing is None:
                await session.rollback()
                return None

            cleaned_checkpoints = existing.checkpoints
            if isinstance(existing.checkpoints, dict) and existing.checkpoints.get(
                "indeterminate_units"
            ):
                cleaned_checkpoints = {**existing.checkpoints, "indeterminate_units": {}}

            stmt = (
                sa_update(TaskRow)
                .where(retryable_predicate)
                .values(
                    status=TaskStatus.PENDING.value,
                    error=None,
                    error_code=None,
                    result_path=None,
                    checkpoints=cleaned_checkpoints,
                    owner_id=None,
                    lease_token=func.coalesce(TaskRow.lease_token, 0) + 1,
                    lease_expires_at=None,
                    deadline_at=fresh_deadline_at,
                    defer_reason=None,
                    deferred_quota_scope=None,
                    next_retry_at=None,
                    defer_count=0,
                    first_deferred_at=None,
                    wait_deadline_at=None,
                    updated_at=current,
                )
                .returning(TaskRow)
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            await session.commit()
            return row_to_task(row) if row is not None else None

    async def release_lease(
        self,
        task_id: str,
        *,
        owner_id: str,
        lease_token: int,
        now: datetime | None = None,
    ) -> bool:
        current = _as_utc(now) or _utcnow()
        async with self._session_factory() as session:
            result = await session.execute(
                sa_update(TaskRow)
                .where(
                    TaskRow.task_id == task_id,
                    TaskRow.deleted_at.is_(None),
                    TaskRow.status.not_in(_TERMINAL_VALUES),
                    TaskRow.owner_id == owner_id,
                    TaskRow.lease_token == lease_token,
                )
                .values(owner_id=None, lease_expires_at=None, updated_at=current)
            )
            await session.commit()
            return (result.rowcount or 0) == 1

    async def mark_deleting(self, task_id: str, *, now: datetime | None = None) -> Task | None:
        # Атомарно отбираем право записи и блокируем повторный подбор до очистки MinIO;
        # возвращаем строку (включая уже помеченную при повторе после частичного сбоя).
        current = _as_utc(now) or _utcnow()
        async with self._session_factory() as session:
            stmt = (
                sa_update(TaskRow)
                .where(TaskRow.task_id == task_id)
                .values(
                    deleted_at=case(
                        (TaskRow.deleted_at.is_(None), current),
                        else_=TaskRow.deleted_at,
                    ),
                    owner_id=None,
                    lease_expires_at=None,
                    lease_token=func.coalesce(TaskRow.lease_token, 0) + 1,
                    updated_at=current,
                )
                .returning(TaskRow)
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            await session.commit()
            return row_to_task(row) if row is not None else None

    async def mark_stale_as_interrupted(self, *, now: datetime | None = None) -> int:
        # Прежняя семантика INTERRUPTED сохраняется для старых задач (PENDING/PROCESSING)
        # без input_manifest и без действующей аренды; восстановимые задачи и активные
        # владельцы не прерываются.
        current = _as_utc(now) or _utcnow()
        async with self._session_factory() as session:
            result = await session.execute(
                sa_update(TaskRow)
                .where(
                    TaskRow.status.in_((TaskStatus.PENDING.value, TaskStatus.PROCESSING.value)),
                    _MANIFEST_MISSING,
                    TaskRow.deleted_at.is_(None),
                    _lease_free_clause(current),
                )
                .values(
                    status=TaskStatus.INTERRUPTED.value,
                    owner_id=None,
                    lease_expires_at=None,
                    updated_at=current,
                )
            )
            await session.commit()
            return result.rowcount or 0

    async def get_checkpoint(
        self, task_id: str, stage: str, unit_key: str
    ) -> TaskCheckpoint | None:
        async with self._session_factory() as session:
            stmt = (
                select(TaskCheckpointRow)
                .join(TaskRow, TaskCheckpointRow.task_id == TaskRow.task_id)
                .where(
                    TaskCheckpointRow.task_id == task_id,
                    TaskCheckpointRow.stage == stage,
                    TaskCheckpointRow.unit_key == unit_key,
                    TaskRow.deleted_at.is_(None),
                )
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            return row_to_checkpoint(row) if row is not None else None

    async def list_checkpoints(
        self, task_id: str, stage: str | None = None
    ) -> list[TaskCheckpoint]:
        async with self._session_factory() as session:
            stmt = (
                select(TaskCheckpointRow)
                .join(TaskRow, TaskCheckpointRow.task_id == TaskRow.task_id)
                .where(
                    TaskCheckpointRow.task_id == task_id,
                    TaskRow.deleted_at.is_(None),
                )
                .order_by(TaskCheckpointRow.stage.asc(), TaskCheckpointRow.unit_key.asc())
            )
            if stage is not None:
                stmt = stmt.where(TaskCheckpointRow.stage == stage)
            rows = (await session.execute(stmt)).scalars().all()
            return [row_to_checkpoint(row) for row in rows]

    async def save_checkpoint_fenced(
        self,
        checkpoint: TaskCheckpoint,
        *,
        owner_id: str | None = None,
        lease_token: int | None = None,
        usage: dict | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Атомарно зафиксировать контрольную точку и (опционально) usage с проверкой владельца."""
        current = _as_utc(now) or _utcnow()
        task_values: dict[str, object] = {"updated_at": current}
        if usage is not None:
            task_values["usage"] = usage

        where_clauses = [
            TaskRow.task_id == checkpoint.task_id,
            TaskRow.deleted_at.is_(None),
        ]
        if owner_id is not None or lease_token is not None:
            where_clauses.extend(
                [
                    TaskRow.status.not_in(_TERMINAL_VALUES),
                    TaskRow.owner_id == owner_id,
                    TaskRow.lease_token == lease_token,
                    TaskRow.lease_expires_at.is_not(None),
                    TaskRow.lease_expires_at > current,
                ]
            )

        async with self._session_factory() as session:
            res = await session.execute(
                sa_update(TaskRow).where(*where_clauses).values(**task_values)
            )
            if (res.rowcount or 0) != 1:
                await session.rollback()
                return False

            existing = await session.get(
                TaskCheckpointRow, (checkpoint.task_id, checkpoint.stage, checkpoint.unit_key)
            )
            if existing is None:
                fresh = checkpoint_to_row(checkpoint)
                fresh.created_at = current
                fresh.updated_at = current
                session.add(fresh)
            else:
                existing.schema_version = checkpoint.schema_version
                existing.fingerprint = checkpoint.fingerprint
                existing.artifact_key = checkpoint.artifact_key
                existing.artifact_sha256 = checkpoint.artifact_sha256
                existing.artifact_size_bytes = checkpoint.artifact_size_bytes
                existing.model = checkpoint.model
                existing.effort = checkpoint.effort
                existing.updated_at = current

            await session.commit()
            return True

    async def delete(self, task_id: str) -> None:
        # Идемпотентно: DELETE ... WHERE по отсутствующей строке — 0 строк, не ошибка.
        async with self._session_factory() as session:
            await session.execute(
                sa_delete(TaskCheckpointRow).where(TaskCheckpointRow.task_id == task_id)
            )
            await session.execute(sa_delete(TaskRow).where(TaskRow.task_id == task_id))
            await session.commit()
