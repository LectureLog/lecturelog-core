"""Хранилище общего темпа, бюджета токенов/суток, резервов и блокировок (A2).

Обеспечивает атомарную координацию между задачами и процессами через PostgreSQL
(короткие транзакции под `pg_advisory_xact_lock`, без удержания транзакции во
время ожидания или HTTP-вызова) и in-memory реализацию для локальных тестов.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import and_, or_, select, text
from sqlalchemy import delete as sa_delete
from sqlalchemy import update as sa_update
from sqlalchemy.ext.asyncio import async_sessionmaker

from lecturelog.config.quota_policy import QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.persistence.orm import (
    QuotaPacingStateRow,
    QuotaPermitRow,
    QuotaTaskReservationRow,
    _as_utc,
)

logger = logging.getLogger(__name__)

# Фиксированный 64-битный ключ advisory-блокировки на время короткой транзакции
# выдачи разрешения, резервирования бюджета и записи блокировок.
_PG_PACING_LOCK_KEY = 7184920319421081
_RPM_WINDOW_SECONDS = 60.0
_TPM_WINDOW_SECONDS = 60.0
_PERMIT_RETENTION_SECONDS = 300.0
_PG_PRUNE_INTERVAL_S = 5.0
_PG_WAKE_CHANNEL = "lecturelog_quota_wake"
_RESERVED_ACTIVE_OUTCOME = "reserved_active"
_FAIRNESS_WAITER_PREFIX = "__fairness_waiter__::"
_FAIRNESS_WAITER_GROUP = "__fairness_waiter__"
_FAIRNESS_WAITER_TTL_S = 0.6
_FAIRNESS_HANDOFF_WINDOW_S = 0.20
_PACIFIC = ZoneInfo("America/Los_Angeles")

DecisionReason = Literal[
    "granted",
    "blocked",
    "scope_inflight",
    "global_inflight",
    "pacing",
    "rpm_window",
    "tpm_window",
    "tpm_oversized",
    "rpd_exhausted",
    "rpd_zero_limit",
    "rpd_reserved_for_required",
    "probe_in_progress",
]


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _ensure_utc(value: datetime | None, clock: Callable[[], datetime]) -> datetime:
    resolved = _as_utc(value)
    if resolved is not None:
        return resolved
    return _as_utc(clock()) or _utcnow()


def pacific_day_key(dt: datetime) -> str:
    """Календарная дата в часовом поясе America/Los_Angeles (ключ суточного сброса RPD)."""
    utc_dt = _as_utc(dt) or _utcnow()
    return utc_dt.astimezone(_PACIFIC).strftime("%Y-%m-%d")


def next_pacific_midnight_utc(dt: datetime) -> datetime:
    """Ближайшая полночь America/Los_Angeles в UTC (корректно учитывает переходы DST)."""
    utc_dt = _as_utc(dt) or _utcnow()
    local = utc_dt.astimezone(_PACIFIC)
    tomorrow = local.date() + timedelta(days=1)
    midnight_local = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=_PACIFIC)
    return midnight_local.astimezone(UTC)


def _effective_permit_tokens(estimated: int, actual: int | None) -> int:
    if actual is not None:
        return max(0, int(actual))
    return max(0, int(estimated))


def _tpm_ready_at(
    window_entries: list[tuple[datetime, int]],
    *,
    effective_tpm: int,
    requested_tokens: int,
) -> datetime | None:
    """Вычислить момент освобождения скользящего окна TPM для requested_tokens."""
    used = sum(toks for _ts, toks in window_entries)
    if used + requested_tokens <= effective_tpm:
        return None
    for ts, toks in window_entries:
        used -= toks
        if used + requested_tokens <= effective_tpm:
            return ts + timedelta(seconds=_TPM_WINDOW_SECONDS)
    if window_entries:
        return window_entries[-1][0] + timedelta(seconds=_TPM_WINDOW_SECONDS)
    return None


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
    estimated_input_tokens: int = 0
    is_probe: bool = False
    priority: str = "required"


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
    is_probe: bool = False
    estimated_input_tokens: int = 0
    effective_tpm: int | None = None
    tpm_window_used: int = 0
    daily_requests_used: int = 0
    daily_requests_limit: int | None = None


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


@dataclass(frozen=True)
class TaskReservationDecision:
    """Результат проверки и резервирования суточного бюджета для обязательных операций задачи."""

    granted: bool
    task_id: str
    scope: QuotaScope
    reserved_requests: int
    required_requests: int
    available_requests: int | None
    reason: str
    next_available_at: datetime | None = None


@dataclass(frozen=True)
class ScopeBudgetSnapshot:
    """Снимок локального расхода и сигналов провайдера по области квоты."""

    scope: QuotaScope
    day_key: str
    tpm_window_used: int
    daily_requests_used: int
    daily_requests_reserved: int
    blocked_until: datetime | None
    blocked_kind: str | None
    daily_provider_exhausted_until: datetime | None
    overload_failures: int
    overload_open_until: datetime | None
    probe_active: bool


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
        estimated_input_tokens: int = 0,
        priority: str = "required",
        overload_threshold: int = 3,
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
        actual_input_tokens: int | None = None,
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

    async def record_overload(
        self,
        *,
        scope: QuotaScope,
        threshold: int = 3,
        cooldown_s: float = 60.0,
        now: datetime | None = None,
    ) -> tuple[bool, datetime | None]: ...

    async def record_success(
        self,
        *,
        scope: QuotaScope,
        now: datetime | None = None,
    ) -> None: ...

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None: ...

    async def reserve_task_budget(
        self,
        *,
        task_id: str,
        scope: QuotaScope,
        required_requests: int,
        estimated_input_tokens: int = 0,
        policy: QuotaPacingPolicy,
        now: datetime | None = None,
    ) -> TaskReservationDecision: ...

    async def release_task_reservation(
        self,
        *,
        task_id: str,
        scope: QuotaScope | None = None,
        now: datetime | None = None,
    ) -> int: ...

    async def budget_snapshot(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> ScopeBudgetSnapshot: ...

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
    daily_day_key: str | None = None
    daily_requests_used: int = 0
    daily_provider_exhausted_until: datetime | None = None
    overload_failures: int = 0
    overload_open_until: datetime | None = None
    probe_holder_id: str | None = None
    probe_expires_at: datetime | None = None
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
    estimated_input_tokens: int = 0
    actual_input_tokens: int | None = None
    reconciled_at: datetime | None = None
    counted_in_daily: bool = True
    is_probe: bool = False
    priority: str = "required"
    consumed_reservation: bool = False


@dataclass
class _MemReservation:
    task_id: str
    scope: QuotaScope
    day_key: str
    reserved_requests: int
    reserved_input_tokens: int
    updated_at: datetime


class InMemoryQuotaStore:
    """In-memory хранилище темпа, бюджета и разрешений (для одного процесса и юнит-тестов)."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _utcnow
        self._lock = asyncio.Lock()
        self._states: dict[str, _MemState] = {}
        self._permits: dict[str, _MemPermit] = {}
        self._reservations: dict[tuple[str, str], _MemReservation] = {}
        self._fairness_waiters: dict[str, tuple[str, datetime]] = {}
        self._last_released_slot: tuple[str, str, datetime] | None = None

    def _prune_locked(self, current: datetime, day_key: str) -> None:
        cutoff = current - timedelta(seconds=_PERMIT_RETENTION_SECONDS)
        stale_ids = [
            pid
            for pid, p in self._permits.items()
            if p.acquired_at < cutoff and (p.released_at is not None or p.expires_at <= current)
        ]
        for pid in stale_ids:
            self._permits.pop(pid, None)
        stale_res = [k for k, r in self._reservations.items() if r.day_key != day_key]
        for key in stale_res:
            self._reservations.pop(key, None)
        stale_waiters = [h for h, (_mk, exp) in self._fairness_waiters.items() if exp <= current]
        for h in stale_waiters:
            self._fairness_waiters.pop(h, None)

    def _sync_daily_state_locked(self, state: _MemState, current: datetime, day_key: str) -> None:
        if state.daily_day_key != day_key:
            state.daily_day_key = day_key
            state.daily_requests_used = 0
            if (
                state.daily_provider_exhausted_until is not None
                and state.daily_provider_exhausted_until <= current
            ):
                state.daily_provider_exhausted_until = None

    def _active_block_locked(
        self, state: _MemState | None, current: datetime
    ) -> tuple[datetime, str] | None:
        if state is None:
            return None
        candidates: list[tuple[datetime, str]] = []
        if (
            state.daily_provider_exhausted_until is not None
            and state.daily_provider_exhausted_until > current
        ):
            candidates.append((state.daily_provider_exhausted_until, "rpd"))
        if state.blocked_until is not None and state.blocked_until > current:
            candidates.append((state.blocked_until, state.blocked_kind or "unknown"))
        if state.overload_open_until is not None and state.overload_open_until > current:
            candidates.append((state.overload_open_until, "upstream_5xx"))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])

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
        estimated_input_tokens: int = 0,
        priority: str = "required",
        overload_threshold: int = 3,
        now: datetime | None = None,
    ) -> QuotaDecision:
        if permit_ttl_s <= 0:
            raise ValueError("permit_ttl_s должен быть > 0")
        est_tokens = max(0, int(estimated_input_tokens))
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            day_key = pacific_day_key(current)
            self._prune_locked(current, day_key)

            for p in self._permits.values():
                if p.released_at is None and p.expires_at <= current:
                    p.released_at = current
                    p.outcome = "expired"

            active_all = [
                p
                for p in self._permits.values()
                if p.released_at is None and p.expires_at > current
            ]
            active_scope = [p for p in active_all if p.scope.key == scope.key]
            global_inflight = len(active_all)
            scope_inflight = len(active_scope)

            state = self._states.get(scope.key)
            if state is not None:
                self._sync_daily_state_locked(state, current, day_key)

            daily_used = state.daily_requests_used if state is not None else 0
            effective_rpd = policy.effective_rpd(scope)
            effective_tpm = policy.effective_tpm(scope)

            if effective_rpd is not None and effective_rpd == 0:
                return QuotaDecision(
                    granted=False,
                    wait_seconds=0.0,
                    reason="rpd_zero_limit",
                    blocked_kind="rpd_zero_limit",
                    blocked_until=None,
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=0,
                )

            active_block = self._active_block_locked(state, current)
            if active_block is not None:
                blocked_until, blocked_kind = active_block
                wait_s = max(0.0, (blocked_until - current).total_seconds())
                return QuotaDecision(
                    granted=False,
                    wait_seconds=wait_s,
                    reason="blocked",
                    blocked_kind=blocked_kind,
                    blocked_until=blocked_until,
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            grant_as_probe = False
            if state is not None and state.overload_failures >= max(1, overload_threshold):
                if (
                    state.probe_holder_id is not None
                    and state.probe_expires_at is not None
                    and state.probe_expires_at > current
                ):
                    wait_s = max(0.0, (state.probe_expires_at - current).total_seconds())
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=wait_s,
                        reason="probe_in_progress",
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=est_tokens,
                        effective_tpm=effective_tpm,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )
                grant_as_probe = True

            if effective_tpm is not None and est_tokens > effective_tpm:
                return QuotaDecision(
                    granted=False,
                    wait_seconds=0.0,
                    reason="tpm_oversized",
                    blocked_kind="tpm_oversized",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            if effective_rpd is not None:
                total_reserved = sum(
                    r.reserved_requests
                    for r in self._reservations.values()
                    if r.scope.key == scope.key and r.day_key == day_key
                )
                own_res = (
                    self._reservations.get((task_id, scope.key)) if task_id is not None else None
                )
                own_reserved = (
                    own_res.reserved_requests
                    if own_res is not None and own_res.day_key == day_key
                    else 0
                )
                other_reserved = max(0, total_reserved - own_reserved)
                midnight_utc = next_pacific_midnight_utc(current)
                midnight_wait = max(0.0, (midnight_utc - current).total_seconds())
                if daily_used + 1 > effective_rpd:
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=midnight_wait,
                        reason="rpd_exhausted",
                        blocked_kind="rpd",
                        blocked_until=midnight_utc,
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=est_tokens,
                        effective_tpm=effective_tpm,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )
                prod_reserve = policy.production_rpd_reserve_for(scope)
                if priority == "optional":
                    if daily_used + total_reserved + prod_reserve + 1 > effective_rpd:
                        return QuotaDecision(
                            granted=False,
                            wait_seconds=midnight_wait,
                            reason="rpd_reserved_for_required",
                            blocked_kind="rpd",
                            blocked_until=midnight_utc,
                            global_inflight=global_inflight,
                            scope_inflight=scope_inflight,
                            estimated_input_tokens=est_tokens,
                            effective_tpm=effective_tpm,
                            daily_requests_used=daily_used,
                            daily_requests_limit=effective_rpd,
                        )
                elif own_reserved == 0 and daily_used + other_reserved + 1 > effective_rpd:
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=midnight_wait,
                        reason="rpd_reserved_for_required",
                        blocked_kind="rpd",
                        blocked_until=midnight_utc,
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=est_tokens,
                        effective_tpm=effective_tpm,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )

            scope_max = policy.max_inflight_for(scope)
            if scope_inflight >= scope_max:
                self._fairness_waiters[holder_id] = (
                    scope.key,
                    current + timedelta(seconds=_FAIRNESS_WAITER_TTL_S),
                )
                soonest = min(p.expires_at for p in active_scope)
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="scope_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            if global_inflight >= policy.global_max_inflight:
                self._fairness_waiters[holder_id] = (
                    "__global__",
                    current + timedelta(seconds=_FAIRNESS_WAITER_TTL_S),
                )
                soonest = min(p.expires_at for p in active_all)
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="global_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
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
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            window_start = current - timedelta(seconds=_RPM_WINDOW_SECONDS)
            window_permits = sorted(
                (
                    p
                    for p in self._permits.values()
                    if p.scope.key == scope.key
                    and p.acquired_at > window_start
                    and p.outcome != "cancelled_before_send"
                ),
                key=lambda item: item.acquired_at,
            )

            window_max = policy.window_max_requests(scope)
            if window_max is not None and len(window_permits) >= window_max:
                blocking_ts = window_permits[len(window_permits) - window_max].acquired_at
                ready_at = blocking_ts + timedelta(seconds=_RPM_WINDOW_SECONDS)
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (ready_at - current).total_seconds()),
                    reason="rpm_window",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=est_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            tpm_entries = [
                (
                    p.acquired_at,
                    _effective_permit_tokens(p.estimated_input_tokens, p.actual_input_tokens),
                )
                for p in window_permits
            ]
            tpm_used = sum(toks for _ts, toks in tpm_entries)
            if effective_tpm is not None and est_tokens > 0:
                ready_at = _tpm_ready_at(
                    tpm_entries,
                    effective_tpm=effective_tpm,
                    requested_tokens=est_tokens,
                )
                if ready_at is not None:
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=max(0.0, (ready_at - current).total_seconds()),
                        reason="tpm_window",
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=est_tokens,
                        effective_tpm=effective_tpm,
                        tpm_window_used=tpm_used,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )

            if not grant_as_probe and self._last_released_slot is not None:
                last_holder, _last_scope, last_rel_at = self._last_released_slot
                elapsed_rel = (current - last_rel_at).total_seconds()
                if last_holder == holder_id and 0.0 <= elapsed_rel < _FAIRNESS_HANDOFF_WINDOW_S:
                    other_markers = [
                        mk
                        for h, (mk, exp) in self._fairness_waiters.items()
                        if h != holder_id and exp > current and mk in ("__global__", scope.key)
                    ]
                    if other_markers:
                        other_is_global = "__global__" in other_markers
                        self._fairness_waiters[holder_id] = (
                            "__global__" if other_is_global else scope.key,
                            current + timedelta(seconds=_FAIRNESS_WAITER_TTL_S),
                        )
                        return QuotaDecision(
                            granted=False,
                            wait_seconds=max(0.01, _FAIRNESS_HANDOFF_WINDOW_S - elapsed_rel),
                            reason="global_inflight" if other_is_global else "scope_inflight",
                            global_inflight=global_inflight,
                            scope_inflight=scope_inflight,
                            estimated_input_tokens=est_tokens,
                            effective_tpm=effective_tpm,
                            daily_requests_used=daily_used,
                            daily_requests_limit=effective_rpd,
                        )

            self._fairness_waiters.pop(holder_id, None)

            consumed_reservation = False
            if priority != "optional" and task_id is not None:
                own_res = self._reservations.get((task_id, scope.key))
                if (
                    own_res is not None
                    and own_res.day_key == day_key
                    and own_res.reserved_requests > 0
                ):
                    own_res.reserved_requests -= 1
                    own_res.updated_at = current
                    consumed_reservation = True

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
                estimated_input_tokens=est_tokens,
                counted_in_daily=True,
                is_probe=grant_as_probe,
                priority=priority,
                consumed_reservation=consumed_reservation,
            )
            self._permits[permit_id] = record

            if state is None:
                state = _MemState(scope=scope, daily_day_key=day_key)
                self._states[scope.key] = state
            self._sync_daily_state_locked(state, current, day_key)
            state.daily_requests_used += 1
            if spacing is not None:
                # Ставим строго от текущего момента, чтобы простой или пауза
                # никогда не накапливали всплеск стартов.
                state.next_allowed_at = current + timedelta(seconds=spacing)
            if grant_as_probe:
                state.probe_holder_id = holder_id
                state.probe_expires_at = expires_at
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
                estimated_input_tokens=est_tokens,
                is_probe=grant_as_probe,
                priority=priority,
            )
            return QuotaDecision(
                granted=True,
                permit=permit,
                wait_seconds=0.0,
                reason="granted",
                global_inflight=global_inflight + 1,
                scope_inflight=scope_inflight + 1,
                is_probe=grant_as_probe,
                estimated_input_tokens=est_tokens,
                effective_tpm=effective_tpm,
                tpm_window_used=tpm_used + est_tokens,
                daily_requests_used=state.daily_requests_used,
                daily_requests_limit=effective_rpd,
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
            new_expires = current + timedelta(seconds=ttl_s)
            record.expires_at = new_expires
            if record.is_probe:
                state = self._states.get(record.scope.key)
                if state is not None and state.probe_holder_id == holder_id:
                    state.probe_expires_at = new_expires
            return True

    async def release_permit(
        self,
        permit_id: str,
        *,
        holder_id: str | None = None,
        outcome: str = "released",
        actual_input_tokens: int | None = None,
        now: datetime | None = None,
    ) -> bool:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            record = self._permits.get(permit_id)
            if record is None:
                return False
            if holder_id is not None and record.holder_id != holder_id:
                return False
            if record.released_at is not None:
                if (
                    record.outcome != "cancelled_before_send"
                    and actual_input_tokens is not None
                    and record.reconciled_at is None
                ):
                    record.actual_input_tokens = max(0, int(actual_input_tokens))
                    record.reconciled_at = current
                return False
            record.released_at = current
            record.outcome = outcome
            if actual_input_tokens is not None:
                record.actual_input_tokens = max(0, int(actual_input_tokens))
                record.reconciled_at = current
            state = self._states.get(record.scope.key)
            if outcome == "cancelled_before_send" and record.counted_in_daily:
                record.counted_in_daily = False
                acq_day = pacific_day_key(record.acquired_at)
                cur_day = pacific_day_key(current)
                if state is not None and state.daily_day_key == acq_day:
                    state.daily_requests_used = max(0, state.daily_requests_used - 1)
                if (
                    record.consumed_reservation
                    and record.priority != "optional"
                    and record.task_id is not None
                    and cur_day == acq_day
                ):
                    res = self._reservations.get((record.task_id, record.scope.key))
                    if res is not None and res.day_key == acq_day:
                        res.reserved_requests += 1
                        res.updated_at = current
            if outcome != "cancelled_before_send":
                self._last_released_slot = (record.holder_id, record.scope.key, current)
            if (
                record.is_probe
                and state is not None
                and state.probe_holder_id == record.holder_id
                and outcome not in ("ok", "upstream_error", "upstream_unavailable")
            ):
                state.probe_holder_id = None
                state.probe_expires_at = None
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
                state = _MemState(scope=scope, daily_day_key=pacific_day_key(current))
                self._states[scope.key] = state
            if kind == "rpd" and (
                state.daily_provider_exhausted_until is None
                or target > state.daily_provider_exhausted_until
            ):
                state.daily_provider_exhausted_until = target
            if state.blocked_until is None or target > state.blocked_until:
                state.blocked_until = target
                state.blocked_kind = kind
            state.updated_at = current
            if (
                state.daily_provider_exhausted_until is not None
                and state.daily_provider_exhausted_until > state.blocked_until
            ):
                return state.daily_provider_exhausted_until
            return state.blocked_until

    async def record_overload(
        self,
        *,
        scope: QuotaScope,
        threshold: int = 3,
        cooldown_s: float = 60.0,
        now: datetime | None = None,
    ) -> tuple[bool, datetime | None]:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            state = self._states.get(scope.key)
            if state is None:
                state = _MemState(scope=scope, daily_day_key=pacific_day_key(current))
                self._states[scope.key] = state
            was_probing = (
                state.probe_holder_id is not None
                and state.probe_expires_at is not None
                and state.probe_expires_at > current
            )
            state.probe_holder_id = None
            state.probe_expires_at = None
            state.overload_failures += 1
            state.updated_at = current
            if was_probing or state.overload_failures >= max(1, threshold):
                target = current + timedelta(seconds=max(0.0, float(cooldown_s)))
                if state.overload_open_until is None or target > state.overload_open_until:
                    state.overload_open_until = target
                return True, state.overload_open_until
            return False, None

    async def record_success(
        self,
        *,
        scope: QuotaScope,
        now: datetime | None = None,
    ) -> None:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            state = self._states.get(scope.key)
            if state is None:
                return
            state.overload_failures = 0
            state.overload_open_until = None
            state.probe_holder_id = None
            state.probe_expires_at = None
            state.updated_at = current

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            state = self._states.get(scope.key)
            active = self._active_block_locked(state, current)
            if active is None:
                return None
            return QuotaBlockState(scope=scope, blocked_until=active[0], blocked_kind=active[1])

    async def reserve_task_budget(
        self,
        *,
        task_id: str,
        scope: QuotaScope,
        required_requests: int,
        estimated_input_tokens: int = 0,
        policy: QuotaPacingPolicy,
        now: datetime | None = None,
    ) -> TaskReservationDecision:
        if required_requests < 0:
            raise ValueError("required_requests должен быть >= 0")
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            day_key = pacific_day_key(current)
            self._prune_locked(current, day_key)
            state = self._states.get(scope.key)
            if state is not None:
                self._sync_daily_state_locked(state, current, day_key)

            effective_rpd = policy.effective_rpd(scope)
            if effective_rpd is not None and effective_rpd == 0 and required_requests > 0:
                return TaskReservationDecision(
                    granted=False,
                    task_id=task_id,
                    scope=scope,
                    reserved_requests=0,
                    required_requests=required_requests,
                    available_requests=0,
                    reason="rpd_zero_limit",
                    next_available_at=None,
                )

            active_block = self._active_block_locked(state, current)
            # Кратковременные cooldown (rpm/tpm/unknown/upstream_5xx) отрабатываются в acquire()
            # и не должны ложно отклонять суточный резерв как rpd_exhausted.
            if active_block is not None and active_block[1] == "rpd":
                return TaskReservationDecision(
                    granted=False,
                    task_id=task_id,
                    scope=scope,
                    reserved_requests=0,
                    required_requests=required_requests,
                    available_requests=0,
                    reason="blocked",
                    next_available_at=active_block[0],
                )

            if effective_rpd is None:
                return TaskReservationDecision(
                    granted=True,
                    task_id=task_id,
                    scope=scope,
                    reserved_requests=0,
                    required_requests=required_requests,
                    available_requests=None,
                    reason="unconfigured",
                    next_available_at=None,
                )

            daily_used = state.daily_requests_used if state is not None else 0
            other_reserved = sum(
                r.reserved_requests
                for r in self._reservations.values()
                if r.scope.key == scope.key and r.day_key == day_key and r.task_id != task_id
            )
            available = max(0, effective_rpd - daily_used - other_reserved)
            if required_requests > available:
                return TaskReservationDecision(
                    granted=False,
                    task_id=task_id,
                    scope=scope,
                    reserved_requests=0,
                    required_requests=required_requests,
                    available_requests=available,
                    reason="rpd_insufficient",
                    next_available_at=next_pacific_midnight_utc(current),
                )

            if required_requests == 0:
                self._reservations.pop((task_id, scope.key), None)
            else:
                self._reservations[(task_id, scope.key)] = _MemReservation(
                    task_id=task_id,
                    scope=scope,
                    day_key=day_key,
                    reserved_requests=required_requests,
                    reserved_input_tokens=max(0, int(estimated_input_tokens)),
                    updated_at=current,
                )
            return TaskReservationDecision(
                granted=True,
                task_id=task_id,
                scope=scope,
                reserved_requests=required_requests,
                required_requests=required_requests,
                available_requests=available - required_requests,
                reason="reserved",
                next_available_at=None,
            )

    async def release_task_reservation(
        self,
        *,
        task_id: str,
        scope: QuotaScope | None = None,
        now: datetime | None = None,
    ) -> int:
        async with self._lock:
            released = 0
            keys = [
                k
                for k in self._reservations
                if k[0] == task_id and (scope is None or k[1] == scope.key)
            ]
            for key in keys:
                rec = self._reservations.pop(key)
                released += rec.reserved_requests
            return released

    async def budget_snapshot(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> ScopeBudgetSnapshot:
        async with self._lock:
            current = _ensure_utc(now, self._clock)
            day_key = pacific_day_key(current)
            self._prune_locked(current, day_key)
            state = self._states.get(scope.key)
            if state is not None:
                self._sync_daily_state_locked(state, current, day_key)

            window_start = current - timedelta(seconds=_TPM_WINDOW_SECONDS)
            tpm_used = sum(
                _effective_permit_tokens(p.estimated_input_tokens, p.actual_input_tokens)
                for p in self._permits.values()
                if p.scope.key == scope.key
                and p.acquired_at > window_start
                and p.outcome != "cancelled_before_send"
            )
            reserved = sum(
                r.reserved_requests
                for r in self._reservations.values()
                if r.scope.key == scope.key and r.day_key == day_key
            )
            probe_active = bool(
                state is not None
                and state.probe_holder_id is not None
                and state.probe_expires_at is not None
                and state.probe_expires_at > current
            )
            return ScopeBudgetSnapshot(
                scope=scope,
                day_key=day_key,
                tpm_window_used=tpm_used,
                daily_requests_used=state.daily_requests_used if state is not None else 0,
                daily_requests_reserved=reserved,
                blocked_until=state.blocked_until
                if state is not None
                and state.blocked_until is not None
                and state.blocked_until > current
                else None,
                blocked_kind=state.blocked_kind
                if state is not None
                and state.blocked_until is not None
                and state.blocked_until > current
                else None,
                daily_provider_exhausted_until=state.daily_provider_exhausted_until
                if state is not None
                and state.daily_provider_exhausted_until is not None
                and state.daily_provider_exhausted_until > current
                else None,
                overload_failures=state.overload_failures if state is not None else 0,
                overload_open_until=state.overload_open_until
                if state is not None
                and state.overload_open_until is not None
                and state.overload_open_until > current
                else None,
                probe_active=probe_active,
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
    """Координация темпа, бюджета токенов/суток и блокировок через PostgreSQL (и SQLite в тестах).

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
        self._bind_url: Any = getattr(bind, "url", None) if bind is not None else None
        self._last_prune_day_key: str | None = None
        self._last_prune_dt: datetime | None = None
        self._registered_waiter_holders: set[str] = set()
        self._wake_callbacks: set[Callable[[], None]] = set()
        self._listener_conn: Any = None
        self._listener_cb: Callable[..., None] | None = None
        self._listener_lock = asyncio.Lock()

    async def _is_postgresql(self) -> bool:
        if self._is_pg is not None:
            return self._is_pg
        async with self._session_factory() as session:
            conn = await session.connection()
            self._is_pg = conn.dialect.name == "postgresql"
            if self._bind_url is None:
                self._bind_url = getattr(getattr(conn, "engine", None), "url", None)
            await session.rollback()
        return self._is_pg

    def is_wake_listener_active(self) -> bool:
        """Проверить, активно ли фоновое LISTEN-соединение."""
        return self._listener_conn is not None and not self._listener_conn.is_closed()

    async def ensure_wake_listener(self, callback: Callable[[], None]) -> bool:
        """Подписать локальный диспетчер на PostgreSQL LISTEN/NOTIFY при освобождении слотов."""
        self._wake_callbacks.add(callback)
        try:
            if not await self._is_postgresql():
                self._wake_callbacks.discard(callback)
                return False
            async with self._listener_lock:
                if not self._wake_callbacks:
                    return False
                if self._listener_conn is not None and not self._listener_conn.is_closed():
                    return True
                self._listener_conn = None
                self._listener_cb = None
                if self._bind_url is None:
                    return False
                import asyncpg

                dsn = self._bind_url.set(drivername="postgresql").render_as_string(
                    hide_password=False
                )
                conn = await asyncpg.connect(dsn)
                if not self._wake_callbacks:
                    with contextlib.suppress(Exception):
                        await conn.close()
                    return False

                def _on_notify(_conn: Any, _pid: int, _channel: str, _payload: str) -> None:
                    for cb in list(self._wake_callbacks):
                        with contextlib.suppress(Exception):
                            cb()

                try:
                    await conn.add_listener(_PG_WAKE_CHANNEL, _on_notify)
                except BaseException:
                    with contextlib.suppress(Exception):
                        await conn.close()
                    raise
                if not self._wake_callbacks:
                    with contextlib.suppress(Exception):
                        await conn.remove_listener(_PG_WAKE_CHANNEL, _on_notify)
                    with contextlib.suppress(Exception):
                        await conn.close()
                    return False
                self._listener_conn = conn
                self._listener_cb = _on_notify
                return True
        except Exception:
            logger.debug(
                "Не удалось запустить LISTEN-подписку %s; продолжаем работу через опрос",
                _PG_WAKE_CHANNEL,
                exc_info=True,
            )
            return False

    async def _close_listener_locked(self) -> None:
        conn = self._listener_conn
        cb = self._listener_cb
        self._listener_conn = None
        self._listener_cb = None
        if conn is None:
            return
        if cb is not None:
            with contextlib.suppress(Exception):
                await conn.remove_listener(_PG_WAKE_CHANNEL, cb)
        with contextlib.suppress(Exception):
            await conn.close()

    async def remove_wake_listener(self, callback: Callable[[], None]) -> None:
        """Отписать диспетчер от LISTEN/NOTIFY и закрыть соединение, если слушателей не осталось."""
        self._wake_callbacks.discard(callback)
        if not self._wake_callbacks:
            async with self._listener_lock:
                if not self._wake_callbacks:
                    await self._close_listener_locked()

    async def aclose(self) -> None:
        """Закрыть фоновое LISTEN-соединение хранилища."""
        self._wake_callbacks.clear()
        async with self._listener_lock:
            await self._close_listener_locked()

    async def _upsert_fairness_waiter(
        self,
        session: Any,
        holder_id: str,
        marker: str,
        current: datetime,
    ) -> None:
        holder_key = holder_id[:128]
        waiter_scope_key = f"{_FAIRNESS_WAITER_PREFIX}{holder_key}"
        waiter_marker = marker[:128]
        expires_at = current + timedelta(seconds=_FAIRNESS_WAITER_TTL_S)
        row = await session.get(QuotaPacingStateRow, waiter_scope_key)
        if row is None:
            session.add(
                QuotaPacingStateRow(
                    scope_key=waiter_scope_key,
                    project_group=_FAIRNESS_WAITER_GROUP,
                    model_group=waiter_marker,
                    next_allowed_at=None,
                    blocked_until=None,
                    blocked_kind=None,
                    daily_day_key=None,
                    daily_requests_used=0,
                    daily_provider_exhausted_until=None,
                    overload_failures=0,
                    overload_open_until=None,
                    probe_holder_id=holder_key,
                    probe_expires_at=expires_at,
                    updated_at=current,
                )
            )
        else:
            row.project_group = _FAIRNESS_WAITER_GROUP
            row.model_group = waiter_marker
            row.probe_holder_id = holder_key
            row.probe_expires_at = expires_at
            row.updated_at = current
        self._registered_waiter_holders.add(holder_key)

    async def _acquire_xact_lock(self, session) -> None:
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": _PG_PACING_LOCK_KEY},
        )

    @staticmethod
    def _sync_daily_row(state: QuotaPacingStateRow, current: datetime, day_key: str) -> None:
        if state.daily_day_key != day_key:
            state.daily_day_key = day_key
            state.daily_requests_used = 0
            exhausted_until = _as_utc(state.daily_provider_exhausted_until)
            if exhausted_until is not None and exhausted_until <= current:
                state.daily_provider_exhausted_until = None

    @staticmethod
    def _active_block_row(
        state: QuotaPacingStateRow | None, current: datetime
    ) -> tuple[datetime, str] | None:
        if state is None:
            return None
        candidates: list[tuple[datetime, str]] = []
        exhausted = _as_utc(state.daily_provider_exhausted_until)
        if exhausted is not None and exhausted > current:
            candidates.append((exhausted, "rpd"))
        blocked_until = _as_utc(state.blocked_until)
        if blocked_until is not None and blocked_until > current:
            candidates.append((blocked_until, state.blocked_kind or "unknown"))
        overload_until = _as_utc(state.overload_open_until)
        if overload_until is not None and overload_until > current:
            candidates.append((overload_until, "upstream_5xx"))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])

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
        estimated_input_tokens: int = 0,
        priority: str = "required",
        overload_threshold: int = 3,
        now: datetime | None = None,
    ) -> QuotaDecision:
        if permit_ttl_s <= 0:
            raise ValueError("permit_ttl_s должен быть > 0")
        current = _ensure_utc(now, self._clock)
        est_tokens = max(0, int(estimated_input_tokens))
        if await self._is_postgresql():
            return await self._try_acquire_tx(
                scope=scope,
                model=model,
                holder_id=holder_id,
                policy=policy,
                permit_ttl_s=permit_ttl_s,
                task_id=task_id,
                stage=stage,
                estimated_input_tokens=est_tokens,
                priority=priority,
                overload_threshold=overload_threshold,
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
                estimated_input_tokens=est_tokens,
                priority=priority,
                overload_threshold=overload_threshold,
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
        estimated_input_tokens: int,
        priority: str,
        overload_threshold: int,
        current: datetime,
        use_pg_lock: bool,
    ) -> QuotaDecision:
        day_key = pacific_day_key(current)
        async with self._session_factory() as session:
            if use_pg_lock:
                await self._acquire_xact_lock(session)

            should_prune = (
                self._last_prune_day_key != day_key
                or self._last_prune_dt is None
                or abs((current - self._last_prune_dt).total_seconds()) >= _PG_PRUNE_INTERVAL_S
            )
            if should_prune:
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
                await session.execute(
                    sa_delete(QuotaTaskReservationRow).where(
                        QuotaTaskReservationRow.day_key != day_key
                    )
                )
                await session.execute(
                    sa_delete(QuotaPacingStateRow).where(
                        QuotaPacingStateRow.project_group == _FAIRNESS_WAITER_GROUP,
                        or_(
                            QuotaPacingStateRow.probe_expires_at.is_(None),
                            QuotaPacingStateRow.probe_expires_at <= current,
                        ),
                    )
                )
                self._last_prune_day_key = day_key
                self._last_prune_dt = current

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
            if state is not None:
                self._sync_daily_row(state, current, day_key)

            daily_used = int(state.daily_requests_used or 0) if state is not None else 0
            effective_rpd = policy.effective_rpd(scope)
            effective_tpm = policy.effective_tpm(scope)

            if effective_rpd is not None and effective_rpd == 0:
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=0.0,
                    reason="rpd_zero_limit",
                    blocked_kind="rpd_zero_limit",
                    blocked_until=None,
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=0,
                )

            active_block = self._active_block_row(state, current)
            if active_block is not None:
                blocked_until, blocked_kind = active_block
                wait_s = max(0.0, (blocked_until - current).total_seconds())
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=wait_s,
                    reason="blocked",
                    blocked_kind=blocked_kind,
                    blocked_until=blocked_until,
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            grant_as_probe = False
            if state is not None and int(state.overload_failures or 0) >= max(
                1, overload_threshold
            ):
                probe_exp = _as_utc(state.probe_expires_at)
                if (
                    state.probe_holder_id is not None
                    and probe_exp is not None
                    and probe_exp > current
                ):
                    wait_s = max(0.0, (probe_exp - current).total_seconds())
                    await session.commit()
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=wait_s,
                        reason="probe_in_progress",
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=estimated_input_tokens,
                        effective_tpm=effective_tpm,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )
                grant_as_probe = True

            if effective_tpm is not None and estimated_input_tokens > effective_tpm:
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=0.0,
                    reason="tpm_oversized",
                    blocked_kind="tpm_oversized",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            res_rows = (
                (
                    await session.execute(
                        select(QuotaTaskReservationRow).where(
                            QuotaTaskReservationRow.scope_key == scope.key,
                            QuotaTaskReservationRow.day_key == day_key,
                        )
                    )
                )
                .scalars()
                .all()
            )
            own_res_row: QuotaTaskReservationRow | None = None
            total_reserved = 0
            for r in res_rows:
                total_reserved += int(r.reserved_requests or 0)
                if task_id is not None and r.task_id == task_id:
                    own_res_row = r
            own_reserved = int(own_res_row.reserved_requests or 0) if own_res_row is not None else 0
            other_reserved = max(0, total_reserved - own_reserved)

            if effective_rpd is not None:
                midnight_utc = next_pacific_midnight_utc(current)
                midnight_wait = max(0.0, (midnight_utc - current).total_seconds())
                if daily_used + 1 > effective_rpd:
                    await session.commit()
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=midnight_wait,
                        reason="rpd_exhausted",
                        blocked_kind="rpd",
                        blocked_until=midnight_utc,
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=estimated_input_tokens,
                        effective_tpm=effective_tpm,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )
                prod_reserve = policy.production_rpd_reserve_for(scope)
                if priority == "optional":
                    if daily_used + total_reserved + prod_reserve + 1 > effective_rpd:
                        await session.commit()
                        return QuotaDecision(
                            granted=False,
                            wait_seconds=midnight_wait,
                            reason="rpd_reserved_for_required",
                            blocked_kind="rpd",
                            blocked_until=midnight_utc,
                            global_inflight=global_inflight,
                            scope_inflight=scope_inflight,
                            estimated_input_tokens=estimated_input_tokens,
                            effective_tpm=effective_tpm,
                            daily_requests_used=daily_used,
                            daily_requests_limit=effective_rpd,
                        )
                elif own_reserved == 0 and daily_used + other_reserved + 1 > effective_rpd:
                    await session.commit()
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=midnight_wait,
                        reason="rpd_reserved_for_required",
                        blocked_kind="rpd",
                        blocked_until=midnight_utc,
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=estimated_input_tokens,
                        effective_tpm=effective_tpm,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )

            scope_max = policy.max_inflight_for(scope)
            if scope_inflight >= scope_max:
                await self._upsert_fairness_waiter(session, holder_id, scope.key, current)
                soonest = min(active_scope_exp)
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="scope_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            if global_inflight >= policy.global_max_inflight:
                await self._upsert_fairness_waiter(session, holder_id, "__global__", current)
                soonest = min(active_all_exp)
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (soonest - current).total_seconds()),
                    reason="global_inflight",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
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
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            window_start = current - timedelta(seconds=_RPM_WINDOW_SECONDS)
            window_rows = (
                await session.execute(
                    select(
                        QuotaPermitRow.acquired_at,
                        QuotaPermitRow.estimated_input_tokens,
                        QuotaPermitRow.actual_input_tokens,
                        QuotaPermitRow.outcome,
                    )
                    .where(
                        QuotaPermitRow.scope_key == scope.key,
                        QuotaPermitRow.acquired_at > window_start,
                    )
                    .order_by(QuotaPermitRow.acquired_at.asc())
                )
            ).all()
            valid_window = [
                (
                    _as_utc(acq) or current,
                    _effective_permit_tokens(int(est or 0), act),
                )
                for acq, est, act, out in window_rows
                if out != "cancelled_before_send"
            ]

            window_max = policy.window_max_requests(scope)
            if window_max is not None and len(valid_window) >= window_max:
                blocking_ts = valid_window[len(valid_window) - window_max][0]
                ready_at = blocking_ts + timedelta(seconds=_RPM_WINDOW_SECONDS)
                await session.commit()
                return QuotaDecision(
                    granted=False,
                    wait_seconds=max(0.0, (ready_at - current).total_seconds()),
                    reason="rpm_window",
                    global_inflight=global_inflight,
                    scope_inflight=scope_inflight,
                    estimated_input_tokens=estimated_input_tokens,
                    effective_tpm=effective_tpm,
                    daily_requests_used=daily_used,
                    daily_requests_limit=effective_rpd,
                )

            tpm_used = sum(toks for _ts, toks in valid_window)
            if effective_tpm is not None and estimated_input_tokens > 0:
                ready_at = _tpm_ready_at(
                    valid_window,
                    effective_tpm=effective_tpm,
                    requested_tokens=estimated_input_tokens,
                )
                if ready_at is not None:
                    await session.commit()
                    return QuotaDecision(
                        granted=False,
                        wait_seconds=max(0.0, (ready_at - current).total_seconds()),
                        reason="tpm_window",
                        global_inflight=global_inflight,
                        scope_inflight=scope_inflight,
                        estimated_input_tokens=estimated_input_tokens,
                        effective_tpm=effective_tpm,
                        tpm_window_used=tpm_used,
                        daily_requests_used=daily_used,
                        daily_requests_limit=effective_rpd,
                    )

            holder_key = holder_id[:128]
            if not grant_as_probe:
                other_waiter_markers = (
                    (
                        await session.execute(
                            select(QuotaPacingStateRow.model_group).where(
                                QuotaPacingStateRow.project_group == _FAIRNESS_WAITER_GROUP,
                                QuotaPacingStateRow.probe_expires_at > current,
                                QuotaPacingStateRow.probe_holder_id != holder_key,
                                QuotaPacingStateRow.model_group.in_(
                                    ("__global__", scope.key[:128])
                                ),
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                if other_waiter_markers:
                    handoff_cutoff = current - timedelta(seconds=_FAIRNESS_HANDOFF_WINDOW_S)
                    last_rel_row = (
                        await session.execute(
                            select(QuotaPermitRow.holder_id, QuotaPermitRow.released_at)
                            .where(
                                QuotaPermitRow.released_at.is_not(None),
                                QuotaPermitRow.released_at > handoff_cutoff,
                                or_(
                                    QuotaPermitRow.outcome.is_(None),
                                    QuotaPermitRow.outcome != "cancelled_before_send",
                                ),
                            )
                            .order_by(QuotaPermitRow.released_at.desc())
                            .limit(1)
                        )
                    ).first()
                    if last_rel_row is not None:
                        last_holder, last_rel_raw = last_rel_row
                        last_rel_at = _as_utc(last_rel_raw)
                        if (
                            last_holder == holder_id
                            and last_rel_at is not None
                            and last_rel_at <= current
                        ):
                            elapsed_rel = (current - last_rel_at).total_seconds()
                            if 0.0 <= elapsed_rel < _FAIRNESS_HANDOFF_WINDOW_S:
                                other_is_global = "__global__" in other_waiter_markers
                                await self._upsert_fairness_waiter(
                                    session,
                                    holder_id,
                                    "__global__" if other_is_global else scope.key,
                                    current,
                                )
                                await session.commit()
                                return QuotaDecision(
                                    granted=False,
                                    wait_seconds=max(
                                        0.01, _FAIRNESS_HANDOFF_WINDOW_S - elapsed_rel
                                    ),
                                    reason=(
                                        "global_inflight" if other_is_global else "scope_inflight"
                                    ),
                                    global_inflight=global_inflight,
                                    scope_inflight=scope_inflight,
                                    estimated_input_tokens=estimated_input_tokens,
                                    effective_tpm=effective_tpm,
                                    daily_requests_used=daily_used,
                                    daily_requests_limit=effective_rpd,
                                )

            if holder_key in self._registered_waiter_holders:
                await session.execute(
                    sa_delete(QuotaPacingStateRow).where(
                        QuotaPacingStateRow.scope_key == f"{_FAIRNESS_WAITER_PREFIX}{holder_key}"
                    )
                )
                self._registered_waiter_holders.discard(holder_key)

            consumed_reservation = False
            if (
                priority != "optional"
                and own_res_row is not None
                and int(own_res_row.reserved_requests or 0) > 0
            ):
                own_res_row.reserved_requests = int(own_res_row.reserved_requests) - 1
                own_res_row.updated_at = current
                consumed_reservation = True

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
                    outcome=_RESERVED_ACTIVE_OUTCOME if consumed_reservation else None,
                    estimated_input_tokens=estimated_input_tokens,
                    actual_input_tokens=None,
                    reconciled_at=None,
                    counted_in_daily=True,
                    is_probe=grant_as_probe,
                    priority=priority,
                )
            )
            next_allowed = (
                current + timedelta(seconds=spacing) if spacing is not None else state_next_allowed
            )
            if state is None:
                state = QuotaPacingStateRow(
                    scope_key=scope.key,
                    project_group=scope.project_group,
                    model_group=scope.model_group,
                    next_allowed_at=next_allowed,
                    blocked_until=None,
                    blocked_kind=None,
                    daily_day_key=day_key,
                    daily_requests_used=1,
                    daily_provider_exhausted_until=None,
                    overload_failures=0,
                    overload_open_until=None,
                    probe_holder_id=holder_id if grant_as_probe else None,
                    probe_expires_at=expires_at if grant_as_probe else None,
                    updated_at=current,
                )
                session.add(state)
            else:
                self._sync_daily_row(state, current, day_key)
                state.daily_requests_used = int(state.daily_requests_used or 0) + 1
                if spacing is not None:
                    state.next_allowed_at = next_allowed
                if grant_as_probe:
                    state.probe_holder_id = holder_id
                    state.probe_expires_at = expires_at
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
                estimated_input_tokens=estimated_input_tokens,
                is_probe=grant_as_probe,
                priority=priority,
            )
            return QuotaDecision(
                granted=True,
                permit=permit,
                wait_seconds=0.0,
                reason="granted",
                global_inflight=global_inflight + 1,
                scope_inflight=scope_inflight + 1,
                is_probe=grant_as_probe,
                estimated_input_tokens=estimated_input_tokens,
                effective_tpm=effective_tpm,
                tpm_window_used=tpm_used + estimated_input_tokens,
                daily_requests_used=int(state.daily_requests_used),
                daily_requests_limit=effective_rpd,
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
        is_pg = await self._is_postgresql()

        async def _do_renew(use_pg_lock: bool) -> bool:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                row = await session.get(QuotaPermitRow, permit_id)
                if (
                    row is None
                    or row.holder_id != holder_id
                    or row.released_at is not None
                    or (_as_utc(row.expires_at) or current) <= current
                ):
                    await session.commit()
                    return False
                row.expires_at = new_expires
                if row.is_probe:
                    state = await session.get(QuotaPacingStateRow, row.scope_key)
                    if state is not None and state.probe_holder_id == holder_id:
                        state.probe_expires_at = new_expires
                await session.commit()
                return True

        if is_pg:
            return await _do_renew(True)
        async with self._sqlite_lock:
            return await _do_renew(False)

    async def release_permit(
        self,
        permit_id: str,
        *,
        holder_id: str | None = None,
        outcome: str = "released",
        actual_input_tokens: int | None = None,
        now: datetime | None = None,
    ) -> bool:
        current = _ensure_utc(now, self._clock)
        is_pg = await self._is_postgresql()

        async def _do_release(use_pg_lock: bool) -> bool:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                row = await session.get(QuotaPermitRow, permit_id)
                if row is None:
                    await session.commit()
                    return False
                if holder_id is not None and row.holder_id != holder_id:
                    await session.commit()
                    return False
                if row.released_at is not None:
                    if (
                        row.outcome != "cancelled_before_send"
                        and actual_input_tokens is not None
                        and row.reconciled_at is None
                    ):
                        row.actual_input_tokens = max(0, int(actual_input_tokens))
                        row.reconciled_at = current
                    await session.commit()
                    return False
                consumed_reservation = row.outcome == _RESERVED_ACTIVE_OUTCOME
                row.released_at = current
                row.outcome = outcome
                if actual_input_tokens is not None:
                    row.actual_input_tokens = max(0, int(actual_input_tokens))
                    row.reconciled_at = current
                state = await session.get(QuotaPacingStateRow, row.scope_key)
                if outcome == "cancelled_before_send" and row.counted_in_daily:
                    row.counted_in_daily = False
                    acq_day = pacific_day_key(_as_utc(row.acquired_at) or current)
                    cur_day = pacific_day_key(current)
                    if state is not None and state.daily_day_key == acq_day:
                        state.daily_requests_used = max(0, int(state.daily_requests_used or 0) - 1)
                    if (
                        consumed_reservation
                        and row.priority != "optional"
                        and row.task_id is not None
                        and cur_day == acq_day
                    ):
                        res = await session.get(
                            QuotaTaskReservationRow, (row.task_id, row.scope_key)
                        )
                        if res is not None and res.day_key == acq_day:
                            res.reserved_requests = int(res.reserved_requests or 0) + 1
                            res.updated_at = current
                if (
                    row.is_probe
                    and state is not None
                    and state.probe_holder_id == row.holder_id
                    and outcome not in ("ok", "upstream_error", "upstream_unavailable")
                ):
                    state.probe_holder_id = None
                    state.probe_expires_at = None
                if use_pg_lock:
                    await session.execute(
                        text("SELECT pg_notify(:chan, :payload)"),
                        {"chan": _PG_WAKE_CHANNEL, "payload": row.scope_key},
                    )
                await session.commit()
                return True

        if is_pg:
            return await _do_release(True)
        async with self._sqlite_lock:
            return await _do_release(False)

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
                    state = QuotaPacingStateRow(
                        scope_key=scope.key,
                        project_group=scope.project_group,
                        model_group=scope.model_group,
                        next_allowed_at=None,
                        blocked_until=target,
                        blocked_kind=kind,
                        daily_day_key=pacific_day_key(current),
                        daily_requests_used=0,
                        daily_provider_exhausted_until=target if kind == "rpd" else None,
                        overload_failures=0,
                        overload_open_until=None,
                        probe_holder_id=None,
                        probe_expires_at=None,
                        updated_at=current,
                    )
                    session.add(state)
                    effective = target
                else:
                    if kind == "rpd":
                        existing_rpd = _as_utc(state.daily_provider_exhausted_until)
                        if existing_rpd is None or target > existing_rpd:
                            state.daily_provider_exhausted_until = target
                    existing = _as_utc(state.blocked_until)
                    if existing is None or target > existing:
                        state.blocked_until = target
                        state.blocked_kind = kind
                        effective = target
                    else:
                        effective = existing
                    rpd_until = _as_utc(state.daily_provider_exhausted_until)
                    if rpd_until is not None and rpd_until > effective:
                        effective = rpd_until
                    state.updated_at = current
                await session.commit()
                return effective

        if is_pg:
            return await _do_record(True)
        async with self._sqlite_lock:
            return await _do_record(False)

    async def record_overload(
        self,
        *,
        scope: QuotaScope,
        threshold: int = 3,
        cooldown_s: float = 60.0,
        now: datetime | None = None,
    ) -> tuple[bool, datetime | None]:
        current = _ensure_utc(now, self._clock)
        is_pg = await self._is_postgresql()

        async def _do_overload(use_pg_lock: bool) -> tuple[bool, datetime | None]:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                state = await session.get(QuotaPacingStateRow, scope.key)
                if state is None:
                    state = QuotaPacingStateRow(
                        scope_key=scope.key,
                        project_group=scope.project_group,
                        model_group=scope.model_group,
                        next_allowed_at=None,
                        blocked_until=None,
                        blocked_kind=None,
                        daily_day_key=pacific_day_key(current),
                        daily_requests_used=0,
                        daily_provider_exhausted_until=None,
                        overload_failures=0,
                        overload_open_until=None,
                        probe_holder_id=None,
                        probe_expires_at=None,
                        updated_at=current,
                    )
                    session.add(state)
                probe_exp = _as_utc(state.probe_expires_at)
                was_probing = (
                    state.probe_holder_id is not None
                    and probe_exp is not None
                    and probe_exp > current
                )
                state.probe_holder_id = None
                state.probe_expires_at = None
                state.overload_failures = int(state.overload_failures or 0) + 1
                state.updated_at = current
                opened = False
                open_until: datetime | None = None
                if was_probing or state.overload_failures >= max(1, threshold):
                    target = current + timedelta(seconds=max(0.0, float(cooldown_s)))
                    existing = _as_utc(state.overload_open_until)
                    if existing is None or target > existing:
                        state.overload_open_until = target
                        open_until = target
                    else:
                        open_until = existing
                    opened = True
                await session.commit()
                return opened, open_until

        if is_pg:
            return await _do_overload(True)
        async with self._sqlite_lock:
            return await _do_overload(False)

    async def record_success(
        self,
        *,
        scope: QuotaScope,
        now: datetime | None = None,
    ) -> None:
        current = _ensure_utc(now, self._clock)
        is_pg = await self._is_postgresql()

        async def _do_success(use_pg_lock: bool) -> None:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                state = await session.get(QuotaPacingStateRow, scope.key)
                if state is not None:
                    state.overload_failures = 0
                    state.overload_open_until = None
                    state.probe_holder_id = None
                    state.probe_expires_at = None
                    state.updated_at = current
                await session.commit()

        if is_pg:
            await _do_success(True)
            return
        async with self._sqlite_lock:
            await _do_success(False)

    async def get_block(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> QuotaBlockState | None:
        current = _ensure_utc(now, self._clock)
        async with self._session_factory() as session:
            state = await session.get(QuotaPacingStateRow, scope.key)
            active = self._active_block_row(state, current)
            if active is None:
                return None
            return QuotaBlockState(scope=scope, blocked_until=active[0], blocked_kind=active[1])

    async def reserve_task_budget(
        self,
        *,
        task_id: str,
        scope: QuotaScope,
        required_requests: int,
        estimated_input_tokens: int = 0,
        policy: QuotaPacingPolicy,
        now: datetime | None = None,
    ) -> TaskReservationDecision:
        if required_requests < 0:
            raise ValueError("required_requests должен быть >= 0")
        current = _ensure_utc(now, self._clock)
        day_key = pacific_day_key(current)
        is_pg = await self._is_postgresql()

        async def _do_reserve(use_pg_lock: bool) -> TaskReservationDecision:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                await session.execute(
                    sa_delete(QuotaTaskReservationRow).where(
                        QuotaTaskReservationRow.day_key != day_key
                    )
                )
                state = await session.get(QuotaPacingStateRow, scope.key)
                if state is not None:
                    self._sync_daily_row(state, current, day_key)
                effective_rpd = policy.effective_rpd(scope)
                if effective_rpd is not None and effective_rpd == 0 and required_requests > 0:
                    await session.commit()
                    return TaskReservationDecision(
                        granted=False,
                        task_id=task_id,
                        scope=scope,
                        reserved_requests=0,
                        required_requests=required_requests,
                        available_requests=0,
                        reason="rpd_zero_limit",
                        next_available_at=None,
                    )
                active_block = self._active_block_row(state, current)
                # Кратковременные cooldown (rpm/tpm/unknown/upstream_5xx) отрабатываются в acquire()
                # и не должны ложно отклонять суточный резерв как rpd_exhausted.
                if active_block is not None and active_block[1] == "rpd":
                    await session.commit()
                    return TaskReservationDecision(
                        granted=False,
                        task_id=task_id,
                        scope=scope,
                        reserved_requests=0,
                        required_requests=required_requests,
                        available_requests=0,
                        reason="blocked",
                        next_available_at=active_block[0],
                    )
                if effective_rpd is None:
                    await session.commit()
                    return TaskReservationDecision(
                        granted=True,
                        task_id=task_id,
                        scope=scope,
                        reserved_requests=0,
                        required_requests=required_requests,
                        available_requests=None,
                        reason="unconfigured",
                        next_available_at=None,
                    )
                daily_used = int(state.daily_requests_used or 0) if state is not None else 0
                res_rows = (
                    (
                        await session.execute(
                            select(QuotaTaskReservationRow).where(
                                QuotaTaskReservationRow.scope_key == scope.key,
                                QuotaTaskReservationRow.day_key == day_key,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                other_reserved = sum(
                    int(r.reserved_requests or 0) for r in res_rows if r.task_id != task_id
                )
                available = max(0, effective_rpd - daily_used - other_reserved)
                if required_requests > available:
                    await session.commit()
                    return TaskReservationDecision(
                        granted=False,
                        task_id=task_id,
                        scope=scope,
                        reserved_requests=0,
                        required_requests=required_requests,
                        available_requests=available,
                        reason="rpd_insufficient",
                        next_available_at=next_pacific_midnight_utc(current),
                    )
                existing = await session.get(QuotaTaskReservationRow, (task_id, scope.key))
                if required_requests == 0:
                    if existing is not None:
                        await session.delete(existing)
                elif existing is None:
                    session.add(
                        QuotaTaskReservationRow(
                            task_id=task_id,
                            scope_key=scope.key,
                            project_group=scope.project_group,
                            model_group=scope.model_group,
                            day_key=day_key,
                            reserved_requests=required_requests,
                            reserved_input_tokens=max(0, int(estimated_input_tokens)),
                            updated_at=current,
                        )
                    )
                else:
                    existing.day_key = day_key
                    existing.reserved_requests = required_requests
                    existing.reserved_input_tokens = max(0, int(estimated_input_tokens))
                    existing.updated_at = current
                await session.commit()
                return TaskReservationDecision(
                    granted=True,
                    task_id=task_id,
                    scope=scope,
                    reserved_requests=required_requests,
                    required_requests=required_requests,
                    available_requests=available - required_requests,
                    reason="reserved",
                    next_available_at=None,
                )

        if is_pg:
            return await _do_reserve(True)
        async with self._sqlite_lock:
            return await _do_reserve(False)

    async def release_task_reservation(
        self,
        *,
        task_id: str,
        scope: QuotaScope | None = None,
        now: datetime | None = None,
    ) -> int:
        is_pg = await self._is_postgresql()

        async def _do_release_res(use_pg_lock: bool) -> int:
            async with self._session_factory() as session:
                if use_pg_lock:
                    await self._acquire_xact_lock(session)
                clauses = [QuotaTaskReservationRow.task_id == task_id]
                if scope is not None:
                    clauses.append(QuotaTaskReservationRow.scope_key == scope.key)
                rows = (
                    (await session.execute(select(QuotaTaskReservationRow).where(*clauses)))
                    .scalars()
                    .all()
                )
                released = sum(int(r.reserved_requests or 0) for r in rows)
                for row in rows:
                    await session.delete(row)
                await session.commit()
                return released

        if is_pg:
            return await _do_release_res(True)
        async with self._sqlite_lock:
            return await _do_release_res(False)

    async def budget_snapshot(
        self,
        scope: QuotaScope,
        *,
        now: datetime | None = None,
    ) -> ScopeBudgetSnapshot:
        current = _ensure_utc(now, self._clock)
        day_key = pacific_day_key(current)
        window_start = current - timedelta(seconds=_TPM_WINDOW_SECONDS)
        async with self._session_factory() as session:
            state = await session.get(QuotaPacingStateRow, scope.key)
            daily_used = 0
            blocked_until: datetime | None = None
            blocked_kind: str | None = None
            rpd_exhausted_until: datetime | None = None
            overload_failures = 0
            overload_open_until: datetime | None = None
            probe_active = False
            if state is not None:
                if state.daily_day_key == day_key:
                    daily_used = int(state.daily_requests_used or 0)
                bu = _as_utc(state.blocked_until)
                if bu is not None and bu > current:
                    blocked_until = bu
                    blocked_kind = state.blocked_kind
                ru = _as_utc(state.daily_provider_exhausted_until)
                if ru is not None and ru > current:
                    rpd_exhausted_until = ru
                overload_failures = int(state.overload_failures or 0)
                ou = _as_utc(state.overload_open_until)
                if ou is not None and ou > current:
                    overload_open_until = ou
                pe = _as_utc(state.probe_expires_at)
                probe_active = bool(
                    state.probe_holder_id is not None and pe is not None and pe > current
                )

            window_rows = (
                await session.execute(
                    select(
                        QuotaPermitRow.estimated_input_tokens,
                        QuotaPermitRow.actual_input_tokens,
                        QuotaPermitRow.outcome,
                    ).where(
                        QuotaPermitRow.scope_key == scope.key,
                        QuotaPermitRow.acquired_at > window_start,
                    )
                )
            ).all()
            tpm_used = sum(
                _effective_permit_tokens(int(est or 0), act)
                for est, act, out in window_rows
                if out != "cancelled_before_send"
            )
            res_rows = (
                (
                    await session.execute(
                        select(QuotaTaskReservationRow.reserved_requests).where(
                            QuotaTaskReservationRow.scope_key == scope.key,
                            QuotaTaskReservationRow.day_key == day_key,
                        )
                    )
                )
                .scalars()
                .all()
            )
            reserved = sum(int(val or 0) for val in res_rows)
            return ScopeBudgetSnapshot(
                scope=scope,
                day_key=day_key,
                tpm_window_used=tpm_used,
                daily_requests_used=daily_used,
                daily_requests_reserved=reserved,
                blocked_until=blocked_until,
                blocked_kind=blocked_kind,
                daily_provider_exhausted_until=rpd_exhausted_until,
                overload_failures=overload_failures,
                overload_open_until=overload_open_until,
                probe_active=probe_active,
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
