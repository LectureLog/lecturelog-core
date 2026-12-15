"""Хранилище общего темпа запросов, блокировок и временных разрешений (A2).

Обеспечивает атомарную координацию между задачами и процессами через PostgreSQL
(короткие транзакции под `pg_advisory_xact_lock`, без удержания транзакции во
время ожидания или HTTP-вызова) и in-memory реализацию для локальных тестов.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol
from uuid import uuid4

from sqlalchemy import and_, or_, select, text
from sqlalchemy import delete as sa_delete
from sqlalchemy import update as sa_update
from sqlalchemy.ext.asyncio import async_sessionmaker

from lecturelog.config.quota_policy import QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.persistence.orm import (
    QuotaPacingStateRow,
    QuotaPermitRow,
    _as_utc,
)

# Фиксированный 64-битный ключ advisory-блокировки на время короткой транзакции
# выдачи разрешения и записи блокировок. Автоматически снимается на COMMIT/ROLLBACK.
_PG_PACING_LOCK_KEY = 7184920319421081
_RPM_WINDOW_SECONDS = 60.0
_PERMIT_RETENTION_SECONDS = 300.0

DecisionReason = Literal[
    "granted",
    "blocked",
    "scope_inflight",
    "global_inflight",
    "pacing",
    "rpm_window",
]


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _ensure_utc(value: datetime | None, clock: Callable[[], datetime]) -> datetime:
    resolved = _as_utc(value)
    if resolved is not None:
        return resolved
    return _as_utc(clock()) or _utcnow()


@dataclass(frozen=True)
class QuotaPermit:
    """Выданное временное разрешение на выполнение одного HTTP-запроса."""

    permit_id: str
    scope: QuotaScope
    model: str
    holder_id: str
    task_id: str | None
    stage: str | None
    acquired_at: datetime
    expires_at: datetime


@dataclass(frozen=True)
class QuotaDecision:
    """Результат атомарной попытки получить разрешение в хранилище квот."""

    granted: bool
    permit: QuotaPermit | None = None
    wait_seconds: float = 0.0
    reason: DecisionReason = "granted"
    blocked_kind: str | None = None
    blocked_until: datetime | None = None
    global_inflight: int = 0
    scope_inflight: int = 0


@dataclass(frozen=True)
class QuotaBlockState:
    """Активная разделяемая блокировка для области квоты."""

    scope: QuotaScope
    blocked_until: datetime
    blocked_kind: str


@dataclass(frozen=True)
class QuotaStoreSnapshot:
    """Снимок активной нагрузки по выданным неистёкшим разрешениям."""

    global_inflight: int
    inflight_by_scope: dict[str, int]


class QuotaPacingStore(Protocol):
    async def try_acquire(
        self,
        *,
        scope: QuotaScope,
        model: str,
        holder_id: str,
        policy: QuotaPacingPolicy,
        permit_ttl_s: float,
        task_id: str | None = None,
        stage: str | None = None,
        now: datetime | None = None,
    ) -> QuotaDecision: ...

    async def renew_permit(
        self,
        permit_id: str,
        *,
        holder_id: str,
        ttl_s: float,
        now: datetime | None = None,
    ) -> bool: ...

    async def release_permit(
        self,
        permit_id: str,
        *,
        holder_id: str | None = None,
        outcome: str = "released",
        now: datetime | None = None,
    ) -> bool: ...

    async def record_block(
        self,
        *,
        scope: QuotaScope,
        blocked_until: datetime,
        kind: str,
        now: datetime | None = None,
    ) -> datetime: ...

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None: ...

    async def active_counts(
        self,
        *,
        now: datetime | None = None,
    ) -> QuotaStoreSnapshot: ...


@dataclass
class _MemState:
    scope: QuotaScope
    next_allowed_at: datetime | None = None
    blocked_until: datetime | None = None
    blocked_kind: str | None = None
    updated_at: datetime | None = None


@dataclass
class _MemPermit:
    permit_id: str
    scope: QuotaScope
    model: str
    holder_id: str
    task_id: str | None
    stage: str | None
    acquired_at: datetime
    expires_at: datetime
    released_at: datetime | None = None
    outcome: str | None = None


class InMemoryQuotaStore:
    """In-memory хранилище темпа и разрешений (для одного процесса и юнит-тестов)."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _utcnow
        self._lock = asyncio.Lock()
        self._states: dict[str, _MemState] = {}
        self._permits: dict[str, _MemPermit] = {}

    def _prune_locked(self, current: datetime) -> None:
        cutoff = current - timedelta(seconds=_PERMIT_RETENTION_SECONDS)
        stale_ids = [
            pid
            for pid, p in self._permits.items()
            if p.acquired_at < cutoff and (p.released_at is not None or p.expires_at <= current)
        ]
        for pid in stale_ids:
            self._permits.pop(pid, None)

    async def try_acquire(
        self,
        *,
        scope: QuotaScope,
        model: str,
        holder_id: str,
        policy: QuotaPacingPolicy,
        permit_ttl_s: float,
        task_id: str | None = None,
        stage: str | None = None,
        now: datetime | None = None,
    ) -> QuotaDecision:
        if permit_ttl_s <= 0:
            raise ValueError("permit_ttl_s должен быть > 0")
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            self._prune_locked(current)

            active_all = [
                p
                for p in self._permits.values()
                if p.released_at is None and p.expires_at > current
            ]
            active_scope = [p for p in active_all if p.scope.key == scope.key]
            global_inflight = len(active_all)
            scope_inflight = len(active_scope)

            state = self._states.get(scope.key)
            if (
                state is not None
                and state.blocked_until is not None
                and state.blocked_until > current
            ):
                wait_s = max(0.0, (state.blocked_until - current).total_seconds())
                return QuotaDecision(
                    granted=False,
                    wait_seconds=wait_s,
                    reason="blocked",
                    blocked_kind=state.blocked_kind or "unknown",
                    blocked_until=state.blocked_until,
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            scope_max = policy.max_inflight_for(scope)
            if scope_inflight >= scope_max:
                soonest = min(p.expires_at for p in active_scope)
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="scope_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            if global_inflight >= policy.global_max_inflight:
                soonest = min(p.expires_at for p in active_all)
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="global_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            spacing = policy.min_spacing_seconds(scope)
            if (
                spacing is not None
                and state is not None
                and state.next_allowed_at is not None
                and state.next_allowed_at > current
            ):
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (state.next_allowed_at - current).total_seconds()),
                    reason="pacing",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            window_max = policy.window_max_requests(scope)
            if window_max is not None:
                window_start = current - timedelta(seconds=_RPM_WINDOW_SECONDS)
                window_ts = sorted(
                    p.acquired_at
                    for p in self._permits.values()
                    if p.scope.key == scope.key and p.acquired_at > window_start
                )
                if len(window_ts) >= window_max:
                    blocking_ts = window_ts[len(window_ts) - window_max]
                    ready_at = blocking_ts + timedelta(seconds=_RPM_WINDOW_SECONDS)
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=max(0.0, (ready_at - current).total_seconds()),
                        reason="rpm_window",
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                    )

            permit_id = uuid4().hex
            expires_at = current + timedelta(seconds=permit_ttl_s)
            record = _MemPermit(
                permit_id=permit_id,
                scope=scope,
                model=model,
                holder_id=holder_id,
                task_id=task_id,
                stage=stage,
                acquired_at=current,
                expires_at=expires_at,
            )
            self._permits[permit_id] = record

            if state is None:
                state = _MemState(scope=scope)
                self._states[scope.key] = state
            if spacing is not None:
                # Ставим строго от текущего момента, чтобы простой или пауза
                # никогда не накапливали всплеск стартов.
                state.next_allowed_at = current + timedelta(seconds=spacing)
            state.updated_at = current

            permit = QuotaPermit(
                permit_id=permit_id,
                scope=scope,
                model=model,
                holder_id=holder_id,
                task_id=task_id,
                stage=stage,
                acquired_at=current,
                expires_at=expires_at,
            )
            return QuotaDecision(
                granted=True,
                permit=permit,
                wait_seconds=0.0,
                reason="granted",
                global_inflight=global_inflight + 1,
                scope_inflight=scope_inflight + 1,
            )

    async def renew_permit(
        self,
        permit_id: str,
        *,
        holder_id: str,
        ttl_s: float,
        now: datetime | None = None,
    ) -> bool:
        if ttl_s <= 0:
            raise ValueError("ttl_s должен быть > 0")
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            record = self._permits.get(permit_id)
            if (
                record is None
                or record.holder_id != holder_id
                or record.released_at is not None
                or record.expires_at <= current
            ):
                return False
            record.expires_at = current + timedelta(seconds=ttl_s)
            return True

    async def release_permit(
        self,
        permit_id: str,
        *,
        holder_id: str | None = None,
        outcome: str = "released",
        now: datetime | None = None,
    ) -> bool:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            record = self._permits.get(permit_id)
            if record is None or record.released_at is not None:
                return False
            if holder_id is not None and record.holder_id != holder_id:
                return False
            record.released_at = current
            record.outcome = outcome
            return True

    async def record_block(
        self,
        *,
        scope: QuotaScope,
        blocked_until: datetime,
        kind: str,
        now: datetime | None = None,
    ) -> datetime:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            target = _ensure_utc(blocked_until, self._clock)
            state = self._states.get(scope.key)
            if state is None:
                state = _MemState(scope=scope)
                self._states[scope.key] = state
            if state.blocked_until is None or target > state.blocked_until:
                state.blocked_until = target
                state.blocked_kind = kind
            state.updated_at = current
            return state.blocked_until

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            state = self._states.get(scope.key)
            if state is None or state.blocked_until is None or state.blocked_until <= current:
                return None
            return QuotaBlockState(
                scope=scope,
                blocked_until=state.blocked_until,
                blocked_kind=state.blocked_kind or "unknown",
            )

    async def active_counts(
        self,
        *,
        now: datetime | None = None,
    ) -> QuotaStoreSnapshot:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            by_scope: dict[str, int] = defaultdict(int)
            total = 0
            for p in self._permits.values():
                if p.released_at is None and p.expires_at > current:
                    total += 1
                    by_scope[p.scope.key] += 1
            return QuotaStoreSnapshot(global_inflight=total, inflight_by_scope=dict(by_scope))


class PostgresQuotaStore:
    """Координация темпа, блокировок и разрешений через PostgreSQL (и SQLite в тестах).

    Все операции выполняются в коротких транзакциях:
    - На PostgreSQL сериализация критической секции идёт через `pg_advisory_xact_lock`,
      которая освобождается сразу на COMMIT/ROLLBACK.
    - На SQLite используется локальный `asyncio.Lock`.
    - Никаких пауз, сна или HTTP-вызовов внутри транзакции не допускается.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock or _utcnow
        self._sqlite_lock = asyncio.Lock()
        bind = getattr(session_factory, "kw", {}).get("bind")
        self._is_pg: bool | None = bind.dialect.name == "postgresql" if bind is not None else None

    async def _is_postgresql(self) -> bool:
        if self._is_pg is not None:
            return self._is_pg
        async with self._session_factory() as session:
            conn = await session.connection()
            self._is_pg = conn.dialect.name == "postgresql"
            await session.rollback()
        return self._is_pg

    async def _acquire_xact_lock(self, session) -> None:
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": _PG_PACING_LOCK_KEY},
        )

    async def try_acquire(
        self,
        *,
        scope: QuotaScope,
        model: str,
        holder_id: str,
        policy: QuotaPacingPolicy,
        permit_ttl_s: float,
        task_id: str | None = None,
        stage: str | None = None,
        now: datetime | None = None,
    ) -> QuotaDecision:
        if permit_ttl_s <= 0:
            raise ValueError("permit_ttl_s должен быть > 0")
        current = _ensure_utc(now, self._clock)
        # Для SQLite берём локальный asyncio.Lock до открытия сессии;
        # на PostgreSQL параллельные вызовы сериализуются через pg_advisory_xact_lock.
        if await self._is_postgresql():
            return await self._try_acquire_tx(
                scope=scope,
                model=model,
                holder_id=holder_id,
                policy=policy,
                permit_ttl_s=permit_ttl_s,
                task_id=task_id,
                stage=stage,
                current=current,
                use_pg_lock=True,
            )
        async with self._sqlite_lock:
            return await self._try_acquire_tx(
                scope=scope,
                model=model,
                holder_id=holder_id,
                policy=policy,
                permit_ttl_s=permit_ttl_s,
                task_id=task_id,
                stage=stage,
                current=current,
                use_pg_lock=False,
            )

    async def _try_acquire_tx(
        self,
        *,
        scope: QuotaScope,
        model: str,
        holder_id: str,
        policy: QuotaPacingPolicy,
        permit_ttl_s: float,
        task_id: str | None,
        stage: str | None,
        current: datetime,
        use_pg_lock: bool,
    ) -> QuotaDecision:
        async with self._session_factory() as session:
            if use_pg_lock:
                await self._acquire_xact_lock(session)

            cutoff = current - timedelta(seconds=_PERMIT_RETENTION_SECONDS)
            await session.execute(
                sa_delete(QuotaPermitRow).where(
                    and_(
                        QuotaPermitRow.acquired_at < cutoff,
                        or_(
                            QuotaPermitRow.released_at.is_not(None),
                            QuotaPermitRow.expires_at <= current,
                        ),
                    )
                )
            )

            # Явно закрываем протухшие разрешения внутри транзакции под блокировкой,
            # чтобы конкурирующий heartbeat (renew_permit) не мог «воскресить» истёкший слот.
            await session.execute(
                sa_update(QuotaPermitRow)
                .where(
                    QuotaPermitRow.released_at.is_(None),
                    QuotaPermitRow.expires_at <= current,
                )
                .values(released_at=current, outcome="expired")
            )

            active_rows = (
                await session.execute(
                    select(QuotaPermitRow.scope_key, QuotaPermitRow.expires_at).where(
                        QuotaPermitRow.released_at.is_(None),
                        QuotaPermitRow.expires_at > current,
                    )
                )
            ).all()
            active_all_exp = [_as_utc(exp) or current for _sk, exp in active_rows]
            active_scope_exp = [
                _as_utc(exp) or current for sk, exp in active_rows if sk == scope.key
            ]
            global_inflight = len(active_all_exp)
            scope_inflight = len(active_scope_exp)

            state = await session.get(QuotaPacingStateRow, scope.key)
            state_blocked_until = _as_utc(state.blocked_until) if state is not None else None
            if (
                state is not None
                and state_blocked_until is not None
                and state_blocked_until > current
            ):
                wait_s = max(0.0, (state_blocked_until - current).total_seconds())
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=wait_s,
                    reason="blocked",
                    blocked_kind=state.blocked_kind or "unknown",
                    blocked_until=state_blocked_until,
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            scope_max = policy.max_inflight_for(scope)
            if scope_inflight >= scope_max:
                soonest = min(active_scope_exp)
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="scope_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            if global_inflight >= policy.global_max_inflight:
                soonest = min(active_all_exp)
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="global_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            spacing = policy.min_spacing_seconds(scope)
            state_next_allowed = _as_utc(state.next_allowed_at) if state is not None else None
            if (
                spacing is not None
                and state_next_allowed is not None
                and state_next_allowed > current
            ):
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (state_next_allowed - current).total_seconds()),
                    reason="pacing",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                )

            window_max = policy.window_max_requests(scope)
            if window_max is not None:
                window_start = current - timedelta(seconds=_RPM_WINDOW_SECONDS)
                window_rows = (
                    (
                        await session.execute(
                            select(QuotaPermitRow.acquired_at)
                            .where(
                                QuotaPermitRow.scope_key == scope.key,
                                QuotaPermitRow.acquired_at > window_start,
                            )
                            .order_by(QuotaPermitRow.acquired_at.asc())
                        )
                    )
                    .scalars()
                    .all()
                )
                window_ts = [_as_utc(ts) or current for ts in window_rows]
                if len(window_ts) >= window_max:
                    blocking_ts = window_ts[len(window_ts) - window_max]
                    ready_at = blocking_ts + timedelta(seconds=_RPM_WINDOW_SECONDS)
                    await session.commit()
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=max(0.0, (ready_at - current).total_seconds()),
                        reason="rpm_window",
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                    )

            permit_id = uuid4().hex
            expires_at = current + timedelta(seconds=permit_ttl_s)
            session.add(
                QuotaPermitRow(
                    permit_id=permit_id,
                    scope_key=scope.key,
                    project_group=scope.project_group,
                    model_group=scope.model_group,
                    model=model,
                    holder_id=holder_id,
                    task_id=task_id,
                    stage=stage,
                    acquired_at=current,
                    expires_at=expires_at,
                    released_at=None,
                    outcome=None,
                )
            )
            next_allowed = (
                current + timedelta(seconds=spacing) if spacing is not None else state_next_allowed
            )
            if state is None:
                session.add(
                    QuotaPacingStateRow(
                        scope_key=scope.key,
                        project_group=scope.project_group,
                        model_group=scope.model_group,
                        next_allowed_at=next_allowed,
                        blocked_until=None,
                        blocked_kind=None,
                        updated_at=current,
                    )
                )
            else:
                if spacing is not None:
                    state.next_allowed_at = next_allowed
                state.updated_at = current

            await session.commit()

            permit = QuotaPermit(
                permit_id=permit_id,
                scope=scope,
                model=model,
                holder_id=holder_id,
                task_id=task_id,
                stage=stage,
                acquired_at=current,
                expires_at=expires_at,
            )
            return QuotaDecision(
                granted=True,
                permit=permit,
                wait_seconds=0.0,
                reason="granted",
                global_inflight=global_inflight + 1,
                scope_inflight=scope_inflight + 1,
            )

    async def renew_permit(
        self,
        permit_id: str,
        *,
        holder_id: str,
        ttl_s: float,
        now: datetime | None = None,
    ) -> bool:
        if ttl_s <= 0:
            raise ValueError("ttl_s должен быть > 0")
        current = _ensure_utc(now, self._clock)
        new_expires = current + timedelta(seconds=ttl_s)
        if await self._is_postgresql():
            async with self._session_factory() as session:
                await self._acquire_xact_lock(session)
                result = await session.execute(
                    sa_update(QuotaPermitRow)
                    .where(
                        QuotaPermitRow.permit_id == permit_id,
                        QuotaPermitRow.holder_id == holder_id,
                        QuotaPermitRow.released_at.is_(None),
                        QuotaPermitRow.expires_at > current,
                    )
                    .values(expires_at=new_expires)
                )
                await session.commit()
                return bool(result.rowcount and result.rowcount > 0)
        async with self._sqlite_lock, self._session_factory() as session:
            result = await session.execute(
                sa_update(QuotaPermitRow)
                .where(
                    QuotaPermitRow.permit_id == permit_id,
                    QuotaPermitRow.holder_id == holder_id,
                    QuotaPermitRow.released_at.is_(None),
                    QuotaPermitRow.expires_at > current,
                )
                .values(expires_at=new_expires)
            )
            await session.commit()
            return bool(result.rowcount and result.rowcount > 0)

    async def release_permit(
        self,
        permit_id: str,
        *,
        holder_id: str | None = None,
        outcome: str = "released",
        now: datetime | None = None,
    ) -> bool:
        current = _ensure_utc(now, self._clock)
        clauses = [
            QuotaPermitRow.permit_id == permit_id,
            QuotaPermitRow.released_at.is_(None),
        ]
        if holder_id is not None:
            clauses.append(QuotaPermitRow.holder_id == holder_id)
        async with self._session_factory() as session:
            result = await session.execute(
                sa_update(QuotaPermitRow)
                .where(*clauses)
                .values(released_at=current, outcome=outcome)
            )
            await session.commit()
            return bool(result.rowcount and result.rowcount > 0)

    async def record_block(
        self,
        *,
        scope: QuotaScope,
        blocked_until: datetime,
        kind: str,
        now: datetime | None = None,
    ) -> datetime:
        current = _ensure_utc(now, self._clock)
        target = _ensure_utc(blocked_until, self._clock)
        is_pg = await self._is_postgresql()

        async def _do_record(use_pg_lock: bool) -> datetime:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                state = await session.get(QuotaPacingStateRow, scope.key)
                if state is None:
                    session.add(
                        QuotaPacingStateRow(
                            scope_key=scope.key,
                            project_group=scope.project_group,
                            model_group=scope.model_group,
                            next_allowed_at=None,
                            blocked_until=target,
                            blocked_kind=kind,
                            updated_at=current,
                        )
                    )
                    effective = target
                else:
                    existing = _as_utc(state.blocked_until)
                    if existing is None or target > existing:
                        state.blocked_until = target
                        state.blocked_kind = kind
                        effective = target
                    else:
                        effective = existing
                    state.updated_at = current
                await session.commit()
                return effective

        if is_pg:
            return await _do_record(True)
        async with self._sqlite_lock:
            return await _do_record(False)

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None:
        current = _ensure_utc(now, self._clock)
        async with self._session_factory() as session:
            state = await session.get(QuotaPacingStateRow, scope.key)
            if state is None:
                return None
            blocked_until = _as_utc(state.blocked_until)
            if blocked_until is None or blocked_until <= current:
                return None
            return QuotaBlockState(
                scope=scope,
                blocked_until=blocked_until,
                blocked_kind=state.blocked_kind or "unknown",
            )

    async def active_counts(
        self,
        *,
        now: datetime | None = None,
    ) -> QuotaStoreSnapshot:
        current = _ensure_utc(now, self._clock)
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        select(QuotaPermitRow.scope_key).where(
                            QuotaPermitRow.released_at.is_(None),
                            QuotaPermitRow.expires_at > current,
                        )
                    )
                )
                .scalars()
                .all()
            )
            by_scope: dict[str, int] = defaultdict(int)
            for sk in rows:
                by_scope[sk] += 1
            return QuotaStoreSnapshot(global_inflight=len(rows), inflight_by_scope=dict(by_scope))
