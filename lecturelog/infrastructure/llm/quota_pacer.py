"""Глобальный диспетчер темпа и параллелизма LLM-запросов (A2).

Координирует запросы всех стадий и конкурирующих лекций поверх общего
`QuotaPacingStore` (PostgreSQL или in-memory) и локального `ModelCooldown`:
- справедливая очередь ожидающих по `task_id` (round-robin без голодания);
- отсутствие head-of-line блокировки между независимыми группами квот;
- повторная проверка локальных и разделяемых блокировок перед каждой отправкой;
- явная диагностика ненастроенных областей без автоматического повышения нагрузки;
- продление временных разрешений (heartbeat) и гарантированное освобождение
  при завершении и отмене.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import socket
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from lecturelog.config.quota_policy import QuotaPacingPolicy, QuotaScope
from lecturelog.infrastructure.llm.model_cooldown import CooldownBlock, ModelCooldown
from lecturelog.infrastructure.llm.quota_store import (
    QuotaDecision,
    QuotaPacingStore,
    QuotaPermit,
    ScopeBudgetSnapshot,
    TaskReservationDecision,
)
from lecturelog.infrastructure.llm.telemetry import (
    ActiveOperation,
    RouterAttemptEvent,
    RouterTelemetrySink,
)

logger = logging.getLogger(__name__)

_DEFAULT_PERMIT_TTL_S = 30.0
_DEFAULT_HEARTBEAT_INTERVAL_S = 10.0
_DEFAULT_POLL_INTERVAL_S = 0.1
_CACHEABLE_SCOPE_REASONS = frozenset(
    {
        "scope_inflight",
        "pacing",
        "rpm_window",
        "probe_in_progress",
        "blocked",
        "rpd_exhausted",
        "rpd_zero_limit",
    }
)


def _default_holder_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"


@dataclass(frozen=True)
class AcquiredPermit:
    """Выданное диспетчером разрешение на одну HTTP-попытку."""

    model: str
    scope: QuotaScope
    permit: QuotaPermit
    is_probe: bool
    wait_ms: float
    queue_depth: int
    active_inflight: int
    scope_inflight: int
    estimated_input_tokens: int = 0
    priority: str = "required"
    effective_tpm: int | None = None
    tpm_window_used: int = 0
    daily_requests_used: int = 0
    daily_requests_limit: int | None = None


@dataclass(frozen=True)
class QuotaAcquireBlocked:
    """Все разрешённые модели заблокированы дольше допустимого ожидания."""

    block: CooldownBlock
    unknown_probes_exhausted: bool = False
    wait_ms: float = 0.0
    queue_depth: int = 0
    active_inflight: int = 0
    reason: str = "blocked"
    estimated_input_tokens: int = 0
    effective_tpm: int | None = None
    daily_requests_used: int = 0
    daily_requests_limit: int | None = None
    quota_source: str = "provider"
    quota_scope: str | None = None


@dataclass(frozen=True)
class PacerDiagnosticsSnapshot:
    """Снимок диагностики глобального диспетчера темпа (без `task_id` и секретов)."""

    wait_ms: float
    avg_wait_ms: float
    last_wait_ms: float
    max_wait_ms: float
    queue_depth: int
    max_queue_depth: int
    active_inflight: int
    max_active_inflight: int
    active_by_scope: dict[str, int]
    total_acquired: int
    unconfigured_scopes: tuple[str, ...]
    global_max_inflight: int
    scarce_max_inflight: int
    rpm_utilization: float
    tpm_utilization: float = 0.8
    estimated_input_tokens_total: int = 0
    reconciled_input_tokens_total: int = 0
    cancelled_before_send_total: int = 0
    unconfigured_dimensions_by_scope: dict[str, tuple[str, ...]] = field(default_factory=dict)
    local_budget_by_scope: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wait_ms": self.wait_ms,
            "avg_wait_ms": self.avg_wait_ms,
            "last_wait_ms": self.last_wait_ms,
            "max_wait_ms": self.max_wait_ms,
            "queue_depth": self.queue_depth,
            "max_queue_depth": self.max_queue_depth,
            "active_inflight": self.active_inflight,
            "max_active_inflight": self.max_active_inflight,
            "active_by_scope": dict(self.active_by_scope),
            "total_acquired": self.total_acquired,
            "unconfigured_scopes": list(self.unconfigured_scopes),
            "global_max_inflight": self.global_max_inflight,
            "scarce_max_inflight": self.scarce_max_inflight,
            "rpm_utilization": self.rpm_utilization,
            "tpm_utilization": self.tpm_utilization,
            "estimated_input_tokens_total": self.estimated_input_tokens_total,
            "reconciled_input_tokens_total": self.reconciled_input_tokens_total,
            "cancelled_before_send_total": self.cancelled_before_send_total,
            "unconfigured_dimensions_by_scope": {
                k: list(v) for k, v in sorted(self.unconfigured_dimensions_by_scope.items())
            },
            "local_budget_by_scope": dict(self.local_budget_by_scope),
        }


@dataclass
class _Waiter:
    waiter_id: int
    task_key: str
    task_id: str | None
    stage: str | None
    models: tuple[str, ...]
    exclude: frozenset[str]
    preferred: str | None
    key_id: str | None
    project_group: str | None
    enqueued_monotonic: float
    deadline_monotonic: float | None
    operation: ActiveOperation | None
    estimated_input_tokens: int = 0
    priority: str = "required"
    ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    result: AcquiredPermit | QuotaAcquireBlocked | None = None
    error: BaseException | None = None
    next_wait_s: float | None = None
    wait_probe_events: list[asyncio.Event] = field(default_factory=list)
    observed_queue_depth: int = 0
    diagnosed_unconfigured: set[str] = field(default_factory=set)
    in_queue: bool = False


class GlobalQuotaPacer:
    """Справедливый глобальный диспетчер квот и темпа отправки запросов."""

    def __init__(
        self,
        *,
        store: QuotaPacingStore,
        policy: QuotaPacingPolicy,
        cooldown: ModelCooldown,
        telemetry: RouterTelemetrySink | None = None,
        holder_id: str | None = None,
        permit_ttl_s: float = _DEFAULT_PERMIT_TTL_S,
        heartbeat_interval_s: float | None = _DEFAULT_HEARTBEAT_INTERVAL_S,
        poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        jitter: Callable[[], float] | None = None,
    ) -> None:
        if permit_ttl_s <= 0:
            raise ValueError("permit_ttl_s должен быть > 0")
        if heartbeat_interval_s is not None and heartbeat_interval_s <= 0:
            raise ValueError("heartbeat_interval_s должен быть > 0 или None")
        if heartbeat_interval_s is not None and heartbeat_interval_s >= permit_ttl_s:
            raise ValueError("heartbeat_interval_s должен быть строго меньше permit_ttl_s")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s должен быть > 0")

        self._store = store
        self._policy = policy
        self._cooldown = cooldown
        self._telemetry = telemetry
        self._holder_id = holder_id or _default_holder_id()
        self._permit_ttl_s = float(permit_ttl_s)
        self._heartbeat_interval_s = (
            float(heartbeat_interval_s) if heartbeat_interval_s is not None else None
        )
        self._poll_interval_s = float(poll_interval_s)
        self._clock = clock or time.monotonic
        self._wall_clock = wall_clock or cooldown.now
        self._sleep = sleep
        self._jitter = jitter or random.random
        self._jitter_explicit = jitter is not None

        self._dispatch_lock = asyncio.Lock()
        self._wake_event = asyncio.Event()
        self._dispatch_gen: int = 0
        self._last_unproductive_gen: int = -1
        self._next_poll_mono: float = 0.0
        self._wake_listener_registered: bool = False
        self._wake_listener_ensuring: bool = False
        self._closed: bool = False
        self._waiter_seq = 0
        self._queues_by_task: dict[str, deque[_Waiter]] = {}
        self._rr_order: deque[str] = deque()

        self._heartbeats: dict[str, asyncio.Task[None]] = {}
        self._active_permits: dict[str, QuotaScope] = {}
        self._released_permits: set[str] = set()

        # Диагностические агрегаты (без task_id и секретов).
        self._warned_unconfigured_scopes: set[str] = set()
        self._unconfigured_scopes: set[str] = set()
        self._unconfigured_dimensions_by_scope: dict[str, tuple[str, ...]] = {}
        self._known_scopes: dict[str, QuotaScope] = {sc.key: sc for sc in policy.limits}
        self._total_acquired: int = 0
        self._total_wait_ms: float = 0.0
        self._last_wait_ms: float = 0.0
        self._max_wait_ms: float = 0.0
        self._max_queue_depth: int = 0
        self._max_active_inflight: int = 0
        self._estimated_input_tokens_total: int = 0
        self._reconciled_input_tokens_total: int = 0
        self._cancelled_before_send_total: int = 0

    @property
    def policy(self) -> QuotaPacingPolicy:
        return self._policy

    @property
    def holder_id(self) -> str:
        return self._holder_id

    def _now_dt(self) -> datetime:
        return datetime.fromtimestamp(self._wall_clock(), tz=UTC)

    def _current_queue_depth(self) -> int:
        return sum(len(q) for q in self._queues_by_task.values())

    def _notify_waiters(self) -> None:
        self._dispatch_gen += 1
        self._next_poll_mono = 0.0
        old = self._wake_event
        self._wake_event = asyncio.Event()
        old.set()

    def _enqueue_locked(self, waiter: _Waiter) -> None:
        self._dispatch_gen += 1
        queue = self._queues_by_task.get(waiter.task_key)
        if queue is None:
            queue = deque()
            self._queues_by_task[waiter.task_key] = queue
            self._rr_order.append(waiter.task_key)
        queue.append(waiter)
        waiter.in_queue = True

    def _remove_waiter_locked(self, waiter: _Waiter) -> None:
        if not waiter.in_queue:
            return
        waiter.in_queue = False
        queue = self._queues_by_task.get(waiter.task_key)
        if queue is None:
            return
        with contextlib.suppress(ValueError):
            queue.remove(waiter)
        if not queue:
            self._queues_by_task.pop(waiter.task_key, None)
            with contextlib.suppress(ValueError):
                self._rr_order.remove(waiter.task_key)

    def _rotate_task_to_back_locked(self, task_key: str) -> None:
        if task_key not in self._queues_by_task:
            return
        with contextlib.suppress(ValueError):
            self._rr_order.remove(task_key)
        self._rr_order.append(task_key)

    def _diagnose_unconfigured_scope(
        self,
        scope: QuotaScope,
        *,
        model: str,
        waiter: _Waiter,
    ) -> None:
        self._known_scopes[scope.key] = scope
        missing_dims = self._policy.unconfigured_dimensions(scope)
        if missing_dims:
            self._unconfigured_dimensions_by_scope[scope.key] = missing_dims
        if self._policy.is_configured(scope):
            return
        self._unconfigured_scopes.add(scope.key)
        if scope.key not in self._warned_unconfigured_scopes:
            self._warned_unconfigured_scopes.add(scope.key)
            logger.warning(
                "Лимит квоты не настроен для области %s (project_group=%s, model_group=%s, "
                "отсутствуют=%s): применяется консервативный предел max_inflight=%d без "
                "автоматического повышения нагрузки",
                scope.key,
                scope.project_group,
                scope.model_group,
                ",".join(missing_dims),
                self._policy.max_inflight_for(scope),
            )
        if scope.key not in waiter.diagnosed_unconfigured:
            waiter.diagnosed_unconfigured.add(scope.key)
            if waiter.operation is not None:
                waiter.operation.record_unconfigured_quota_scope(
                    model=model,
                    quota_scope=scope.key,
                    unconfigured_dimensions=missing_dims,
                    fallback_sink=self._telemetry,
                )
            elif self._telemetry is not None:
                self._telemetry.record(
                    RouterAttemptEvent(
                        event_type="quota_limit_unconfigured",
                        operation_id=uuid4().hex[:16],
                        task_id=waiter.task_id,
                        stage=waiter.stage or "unknown",
                        work_unit="direct",
                        timestamp=self._wall_clock(),
                        model=model,
                        outcome="unconfigured",
                        quota_scope=scope.key,
                        quota_source="local_forecast",
                        unconfigured_dimensions=missing_dims,
                    )
                )

    def _start_heartbeat(self, permit: QuotaPermit) -> None:
        if self._heartbeat_interval_s is None:
            return
        interval = self._heartbeat_interval_s

        async def _beat() -> None:
            expires_mono = self._clock() + self._permit_ttl_s
            consecutive_errors = 0
            max_consecutive_errors = 5
            next_sleep = interval
            try:
                while True:
                    sleep_fn = self._sleep or asyncio.sleep
                    await sleep_fn(next_sleep)
                    if permit.permit_id in self._released_permits:
                        return
                    attempt_started_mono = self._clock()
                    try:
                        renewed = await self._store.renew_permit(
                            permit.permit_id,
                            holder_id=self._holder_id,
                            ttl_s=self._permit_ttl_s,
                            now=self._now_dt(),
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        consecutive_errors += 1
                        remaining_s = expires_mono - self._clock()
                        if remaining_s <= 0 or consecutive_errors >= max_consecutive_errors:
                            logger.warning(
                                "Heartbeat разрешения %s (scope=%s) остановлен после %d ошибок "
                                "(остаток TTL=%.3f с)",
                                permit.permit_id,
                                permit.scope.key,
                                consecutive_errors,
                                remaining_s,
                                exc_info=True,
                            )
                            return
                        logger.debug(
                            "Временная ошибка продления разрешения %s (scope=%s, попытка %d/%d)",
                            permit.permit_id,
                            permit.scope.key,
                            consecutive_errors,
                            max_consecutive_errors,
                            exc_info=True,
                        )
                        next_sleep = min(
                            interval,
                            max(0.01, interval * 0.25) * (2 ** (consecutive_errors - 1)),
                            max(0.005, remaining_s * 0.5),
                        )
                        continue
                    if not renewed:
                        return
                    consecutive_errors = 0
                    expires_mono = attempt_started_mono + self._permit_ttl_s
                    next_sleep = interval
            except asyncio.CancelledError:
                raise

        self._heartbeats[permit.permit_id] = asyncio.create_task(_beat())

    async def _pick_soonest_block(
        self,
        blocks: list[CooldownBlock],
    ) -> tuple[CooldownBlock, bool]:
        all_unknown_exhausted = True
        for b in blocks:
            if b.kind != "unknown" or not await self._cooldown.unknown_probes_exhausted(b.model):
                all_unknown_exhausted = False
                break

        non_exhausted: list[CooldownBlock] = []
        for b in blocks:
            if b.kind == "unknown" and await self._cooldown.unknown_probes_exhausted(b.model):
                continue
            non_exhausted.append(b)
        pool = non_exhausted or blocks
        soonest = min(pool, key=lambda item: item.blocked_until)
        return soonest, all_unknown_exhausted

    async def _try_serve_waiter_locked(
        self,
        waiter: _Waiter,
        now_mono: float,
        now_dt: datetime,
        scope_cache: dict[str, QuotaDecision] | None = None,
    ) -> str:
        if waiter.deadline_monotonic is not None and now_mono >= waiter.deadline_monotonic:
            self._remove_waiter_locked(waiter)
            waiter.error = TimeoutError()
            waiter.ready_event.set()
            return "resolved"

        candidates = [m for m in waiter.models if m not in waiter.exclude]
        if not candidates:
            candidates = list(waiter.models)
        if waiter.preferred is not None and waiter.preferred in candidates:
            ordered = [waiter.preferred] + [m for m in candidates if m != waiter.preferred]
        else:
            ordered = list(candidates)

        blocks: list[CooldownBlock] = []
        block_meta: dict[str, tuple[str, str, QuotaDecision | None]] = {}
        oversized_blocks: list[tuple[CooldownBlock, QuotaDecision]] = []
        zero_limit_blocks: list[tuple[CooldownBlock, QuotaDecision | None]] = []
        probe_events: list[asyncio.Event] = []
        non_block_waits: list[tuple[str, float]] = []
        saw_global_full = False
        last_global_inflight = len(self._active_permits)
        overload_threshold = max(1, int(getattr(self._cooldown, "_overload_threshold", 3)))

        for model in ordered:
            scope = self._policy.resolve_scope(
                model,
                key_id=waiter.key_id,
                project_group=waiter.project_group,
            )
            self._diagnose_unconfigured_scope(scope, model=model, waiter=waiter)

            if self._policy.effective_rpd(scope) == 0:
                zero_limit_blocks.append(
                    (
                        CooldownBlock(
                            model=model,
                            kind="rpd_zero_limit",
                            blocked_until=now_dt.timestamp(),
                            remaining_seconds=0.0,
                        ),
                        None,
                    )
                )
                continue

            if type(self._cooldown).acquire is not ModelCooldown.acquire:
                picked_model, is_probe = await self._cooldown.acquire([model]), False
            else:
                picked, cd_block, wait_events = await self._cooldown.try_acquire_with_probe([model])
                if cd_block is not None:
                    blocks.append(cd_block)
                    block_meta[cd_block.model] = ("blocked", "provider", None)
                    continue
                if picked is None:
                    probe_events.extend(wait_events)
                    continue
                picked_model, is_probe = picked

            cached_decision = scope_cache.get(scope.key) if scope_cache is not None else None
            if cached_decision is not None:
                decision = cached_decision
            else:
                decision = await self._store.try_acquire(
                    scope=scope,
                    model=picked_model,
                    holder_id=self._holder_id,
                    policy=self._policy,
                    permit_ttl_s=self._permit_ttl_s,
                    task_id=waiter.task_id,
                    stage=waiter.stage,
                    estimated_input_tokens=waiter.estimated_input_tokens,
                    priority=waiter.priority,
                    overload_threshold=overload_threshold,
                    now=now_dt,
                )
                if (
                    not decision.granted
                    and scope_cache is not None
                    and decision.reason in _CACHEABLE_SCOPE_REASONS
                ):
                    scope_cache[scope.key] = decision
            last_global_inflight = decision.global_inflight

            if decision.granted and decision.permit is not None:
                self._remove_waiter_locked(waiter)
                remaining_queue = self._current_queue_depth()
                observed_q = max(waiter.observed_queue_depth, remaining_queue)
                wait_ms = round(max(0.0, (now_mono - waiter.enqueued_monotonic) * 1000.0), 3)

                self._active_permits[decision.permit.permit_id] = scope
                self._total_acquired += 1
                self._total_wait_ms = round(self._total_wait_ms + wait_ms, 3)
                self._last_wait_ms = wait_ms
                self._max_wait_ms = max(self._max_wait_ms, wait_ms)
                self._max_queue_depth = max(self._max_queue_depth, observed_q)
                self._max_active_inflight = max(self._max_active_inflight, decision.global_inflight)
                self._estimated_input_tokens_total += decision.estimated_input_tokens
                self._start_heartbeat(decision.permit)

                effective_is_probe = is_probe or decision.is_probe
                acquired = AcquiredPermit(
                    model=picked_model,
                    scope=scope,
                    permit=decision.permit,
                    is_probe=effective_is_probe,
                    wait_ms=wait_ms,
                    queue_depth=observed_q,
                    active_inflight=decision.global_inflight,
                    scope_inflight=decision.scope_inflight,
                    estimated_input_tokens=decision.estimated_input_tokens,
                    priority=waiter.priority,
                    effective_tpm=decision.effective_tpm,
                    tpm_window_used=decision.tpm_window_used,
                    daily_requests_used=decision.daily_requests_used,
                    daily_requests_limit=decision.daily_requests_limit,
                )
                if waiter.operation is not None:
                    waiter.operation.record_quota_pacing(
                        model=picked_model,
                        quota_scope=scope.key,
                        wait_ms=wait_ms,
                        queue_depth=observed_q,
                        active_inflight=decision.global_inflight,
                        outcome="granted",
                        estimated_input_tokens=decision.estimated_input_tokens,
                        priority=waiter.priority,
                        quota_source="local_forecast",
                        tpm_window_used=decision.tpm_window_used,
                        effective_tpm=decision.effective_tpm,
                        daily_requests_used=decision.daily_requests_used,
                        daily_requests_limit=decision.daily_requests_limit,
                        fallback_sink=self._telemetry,
                    )
                elif self._telemetry is not None:
                    self._telemetry.record(
                        RouterAttemptEvent(
                            event_type="quota_pacing",
                            operation_id=uuid4().hex[:16],
                            task_id=waiter.task_id,
                            stage=waiter.stage or "unknown",
                            work_unit="direct",
                            timestamp=self._wall_clock(),
                            model=picked_model,
                            outcome="granted",
                            quota_scope=scope.key,
                            wait_ms=wait_ms,
                            queue_depth=observed_q,
                            active_inflight=decision.global_inflight,
                            estimated_input_tokens=decision.estimated_input_tokens,
                            priority=waiter.priority,
                            quota_source="local_forecast",
                            tpm_window_used=decision.tpm_window_used,
                            effective_tpm=decision.effective_tpm,
                            daily_requests_used=decision.daily_requests_used,
                            daily_requests_limit=decision.daily_requests_limit,
                        )
                    )
                waiter.result = acquired
                waiter.ready_event.set()
                return "granted"

            if is_probe:
                self._cooldown.release_probe_nowait(picked_model)

            if decision.reason == "rpd_zero_limit":
                zero_limit_blocks.append(
                    (
                        CooldownBlock(
                            model=picked_model,
                            kind="rpd_zero_limit",
                            blocked_until=now_dt.timestamp(),
                            remaining_seconds=0.0,
                        ),
                        decision,
                    )
                )
                continue

            if decision.reason == "tpm_oversized":
                oversized_blocks.append(
                    (
                        CooldownBlock(
                            model=picked_model,
                            kind="tpm_oversized",
                            blocked_until=now_dt.timestamp(),
                            remaining_seconds=0.0,
                        ),
                        decision,
                    )
                )
                continue

            if (
                decision.reason in ("blocked", "rpd_exhausted", "rpd_reserved_for_required")
                and decision.blocked_until is not None
            ):
                source = "provider" if decision.reason == "blocked" else "local_forecast"
                block_kind = (
                    decision.blocked_kind or "unknown"
                    if decision.reason == "blocked"
                    else decision.reason
                )
                cd_blk = CooldownBlock(
                    model=picked_model,
                    kind=block_kind,
                    blocked_until=decision.blocked_until.timestamp(),
                    remaining_seconds=decision.wait_seconds,
                )
                blocks.append(cd_blk)
                block_meta[picked_model] = (decision.reason, source, decision)
                continue

            non_block_waits.append((decision.reason, decision.wait_seconds))
            if decision.reason == "global_inflight":
                saw_global_full = True
                break

        # Ни один кандидат не смог получить разрешение прямо сейчас.
        current_q = self._current_queue_depth()
        waiter.observed_queue_depth = max(waiter.observed_queue_depth, current_q)
        self._max_queue_depth = max(self._max_queue_depth, current_q)

        if (
            len(oversized_blocks) == len(ordered)
            and not blocks
            and not probe_events
            and not non_block_waits
        ):
            first_block, first_dec = oversized_blocks[0]
            first_scope = self._policy.resolve_scope(
                first_block.model,
                key_id=waiter.key_id,
                project_group=waiter.project_group,
            ).key
            wait_ms = round(max(0.0, (now_mono - waiter.enqueued_monotonic) * 1000.0), 3)
            self._remove_waiter_locked(waiter)
            waiter.result = QuotaAcquireBlocked(
                block=first_block,
                unknown_probes_exhausted=False,
                wait_ms=wait_ms,
                queue_depth=waiter.observed_queue_depth,
                active_inflight=last_global_inflight,
                reason="tpm_oversized",
                estimated_input_tokens=waiter.estimated_input_tokens,
                effective_tpm=first_dec.effective_tpm,
                daily_requests_used=first_dec.daily_requests_used,
                daily_requests_limit=first_dec.daily_requests_limit,
                quota_source="local_forecast",
                quota_scope=first_scope,
            )
            waiter.ready_event.set()
            return "resolved"

        if (
            len(zero_limit_blocks) + len(oversized_blocks) == len(ordered)
            and zero_limit_blocks
            and not blocks
            and not probe_events
            and not non_block_waits
        ):
            first_block, first_dec = zero_limit_blocks[0]
            first_scope = self._policy.resolve_scope(
                first_block.model,
                key_id=waiter.key_id,
                project_group=waiter.project_group,
            ).key
            wait_ms = round(max(0.0, (now_mono - waiter.enqueued_monotonic) * 1000.0), 3)
            self._remove_waiter_locked(waiter)
            waiter.result = QuotaAcquireBlocked(
                block=first_block,
                unknown_probes_exhausted=False,
                wait_ms=wait_ms,
                queue_depth=waiter.observed_queue_depth,
                active_inflight=last_global_inflight,
                reason="rpd_zero_limit",
                estimated_input_tokens=waiter.estimated_input_tokens,
                effective_tpm=first_dec.effective_tpm if first_dec is not None else None,
                daily_requests_used=first_dec.daily_requests_used if first_dec is not None else 0,
                daily_requests_limit=0,
                quota_source="local_forecast",
                quota_scope=first_scope,
            )
            waiter.ready_event.set()
            return "resolved"

        if (
            len(blocks) + len(oversized_blocks) + len(zero_limit_blocks) == len(ordered)
            and blocks
            and not probe_events
            and not non_block_waits
        ):
            soonest, all_unknown_exhausted = await self._pick_soonest_block(blocks)
            soonest_scope = self._policy.resolve_scope(
                soonest.model,
                key_id=waiter.key_id,
                project_group=waiter.project_group,
            ).key
            meta_reason, meta_source, meta_dec = block_meta.get(
                soonest.model, ("blocked", "provider", None)
            )
            wait_ms = round(max(0.0, (now_mono - waiter.enqueued_monotonic) * 1000.0), 3)
            if all_unknown_exhausted:
                self._remove_waiter_locked(waiter)
                waiter.result = QuotaAcquireBlocked(
                    block=soonest,
                    unknown_probes_exhausted=True,
                    wait_ms=wait_ms,
                    queue_depth=waiter.observed_queue_depth,
                    active_inflight=last_global_inflight,
                    reason=meta_reason,
                    estimated_input_tokens=waiter.estimated_input_tokens,
                    effective_tpm=meta_dec.effective_tpm if meta_dec is not None else None,
                    daily_requests_used=(
                        meta_dec.daily_requests_used if meta_dec is not None else 0
                    ),
                    daily_requests_limit=(
                        meta_dec.daily_requests_limit if meta_dec is not None else None
                    ),
                    quota_source=meta_source,
                    quota_scope=soonest_scope,
                )
                waiter.ready_event.set()
                return "resolved"
            if waiter.deadline_monotonic is not None:
                remaining_s = waiter.deadline_monotonic - now_mono
                if soonest.remaining_seconds >= remaining_s:
                    self._remove_waiter_locked(waiter)
                    waiter.result = QuotaAcquireBlocked(
                        block=soonest,
                        unknown_probes_exhausted=False,
                        wait_ms=wait_ms,
                        queue_depth=waiter.observed_queue_depth,
                        active_inflight=last_global_inflight,
                        reason=meta_reason,
                        estimated_input_tokens=waiter.estimated_input_tokens,
                        effective_tpm=meta_dec.effective_tpm if meta_dec is not None else None,
                        daily_requests_used=(
                            meta_dec.daily_requests_used if meta_dec is not None else 0
                        ),
                        daily_requests_limit=(
                            meta_dec.daily_requests_limit if meta_dec is not None else None
                        ),
                        quota_source=meta_source,
                        quota_scope=soonest_scope,
                    )
                    waiter.ready_event.set()
                    return "resolved"
            base_wait = max(0.0, soonest.remaining_seconds)
            if (
                soonest.kind in ("rpm", "tpm")
                and base_wait > 0
                and (self._sleep is None or self._jitter_explicit)
            ):
                jitter_val = max(0.0, min(1.0, float(self._jitter())))
                base_wait += min(0.5, base_wait * 0.15) * jitter_val
                if waiter.deadline_monotonic is not None:
                    base_wait = min(base_wait, max(0.0, waiter.deadline_monotonic - now_mono))
            waiter.next_wait_s = base_wait
            waiter.wait_probe_events = []
            return "waiting"

        wait_candidates: list[float] = [b.remaining_seconds for b in blocks]
        for reason, raw_wait in non_block_waits:
            if reason in ("global_inflight", "scope_inflight", "probe_in_progress"):
                wait_candidates.append(min(max(0.0, raw_wait), self._poll_interval_s))
            else:
                wait_candidates.append(max(0.0, raw_wait))

        waiter.next_wait_s = min(wait_candidates) if wait_candidates else None
        waiter.wait_probe_events = probe_events
        return "global_full" if saw_global_full else "waiting"

    async def _dispatch_once_locked(self) -> None:
        any_progress = False
        while True:
            made_progress = False
            global_full = False
            now_mono = self._clock()
            now_dt = self._now_dt()
            scope_cache: dict[str, QuotaDecision] = {}
            for priority_pass in ("required", "optional"):
                for task_key in list(self._rr_order):
                    queue = self._queues_by_task.get(task_key)
                    if not queue:
                        continue
                    for waiter in list(queue):
                        is_optional = waiter.priority == "optional"
                        if (priority_pass == "required" and is_optional) or (
                            priority_pass == "optional" and not is_optional
                        ):
                            continue
                        status = await self._try_serve_waiter_locked(
                            waiter, now_mono, now_dt, scope_cache=scope_cache
                        )
                        if status == "granted":
                            made_progress = True
                            any_progress = True
                            scope_cache.clear()
                            self._rotate_task_to_back_locked(task_key)
                            break
                        if status == "resolved":
                            made_progress = True
                            any_progress = True
                            break
                        if status == "global_full":
                            global_full = True
                            break
                    if global_full:
                        break
                if global_full:
                    break
            if global_full:
                # Остальные ожидающие не были опрошены из-за global_full: задаём им
                # poll_interval_s, чтобы в multi-process PG они не уснули до дедлайна.
                for q in self._queues_by_task.values():
                    for pending_waiter in q:
                        if pending_waiter.next_wait_s is None:
                            pending_waiter.next_wait_s = self._poll_interval_s
            if not made_progress or global_full:
                break

        if not any_progress:
            self._last_unproductive_gen = self._dispatch_gen
            pending_waits = [
                w.next_wait_s
                for q in self._queues_by_task.values()
                for w in q
                if w.next_wait_s is not None
            ]
            if pending_waits:
                min_wait = max(0.0, min(pending_waits))
                self._next_poll_mono = self._clock() + min_wait if min_wait > 0 else 0.0
            else:
                self._next_poll_mono = 0.0
        else:
            self._next_poll_mono = 0.0

    async def _wait_step(
        self,
        *,
        waiter: _Waiter,
        wake_event: asyncio.Event,
        probe_events: list[asyncio.Event],
        delay: float | None,
    ) -> None:
        if waiter.ready_event.is_set() or wake_event.is_set():
            return
        if delay is not None and delay <= 0:
            return
        if any(ev.is_set() for ev in probe_events):
            return

        tasks: list[asyncio.Task[Any]] = [
            asyncio.create_task(waiter.ready_event.wait()),
            asyncio.create_task(wake_event.wait()),
        ]
        for ev in probe_events:
            tasks.append(asyncio.create_task(ev.wait()))

        sleep_task: asyncio.Task[Any] | None = None
        if self._sleep is not None and delay is not None:
            sleep_task = asyncio.create_task(self._sleep(delay))
            tasks.append(sleep_task)
            wait_timeout = None
        else:
            wait_timeout = delay

        try:
            done, pending = await asyncio.wait(
                tasks,
                timeout=wait_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        if sleep_task is not None and sleep_task in done and not sleep_task.cancelled():
            sleep_task.result()

    async def acquire(
        self,
        models: list[str],
        *,
        exclude: set[str] | None = None,
        preferred: str | None = None,
        wait_timeout_s: float | None = None,
        task_id: str | None = None,
        stage: str | None = None,
        key_id: str | None = None,
        project_group: str | None = None,
        operation: ActiveOperation | None = None,
        estimated_input_tokens: int = 0,
        priority: str = "required",
    ) -> AcquiredPermit | QuotaAcquireBlocked:
        """Получить разрешение на отправку одного запроса с учётом темпа, бюджета и очереди."""
        if not models:
            raise ValueError("models must not be empty")

        now_mono = self._clock()
        deadline_mono = now_mono + wait_timeout_s if wait_timeout_s is not None else None
        resolved_priority = "optional" if priority == "optional" else "required"

        async with self._dispatch_lock:
            self._waiter_seq += 1
            waiter_id = self._waiter_seq
            resolved_task_id = task_id or (operation.task_id if operation is not None else None)
            resolved_stage = stage or (operation.stage if operation is not None else None)
            task_key = resolved_task_id or f"__anon__:{waiter_id}"
            waiter = _Waiter(
                waiter_id=waiter_id,
                task_key=task_key,
                task_id=resolved_task_id,
                stage=resolved_stage,
                models=tuple(models),
                exclude=frozenset(exclude or ()),
                preferred=preferred,
                key_id=key_id,
                project_group=project_group,
                enqueued_monotonic=now_mono,
                deadline_monotonic=deadline_mono,
                operation=operation,
                estimated_input_tokens=max(0, int(estimated_input_tokens)),
                priority=resolved_priority,
            )
            self._enqueue_locked(waiter)

        returned_result = False
        try:
            while True:
                need_wake_listener = False
                async with self._dispatch_lock:
                    now_mono = self._clock()
                    deadline_hit = deadline_mono is not None and now_mono >= deadline_mono
                    skip_dispatch = (
                        self._sleep is None
                        and not deadline_hit
                        and self._last_unproductive_gen == self._dispatch_gen
                        and now_mono < self._next_poll_mono
                        and waiter.next_wait_s is not None
                    )
                    if not waiter.ready_event.is_set() and not skip_dispatch:
                        await self._dispatch_once_locked()
                    if waiter.ready_event.is_set():
                        if waiter.error is not None:
                            raise waiter.error
                        assert waiter.result is not None
                        returned_result = True
                        return waiter.result

                    wake_ev = self._wake_event
                    delay = (
                        max(0.0, self._next_poll_mono - self._clock())
                        if skip_dispatch
                        else waiter.next_wait_s
                    )
                    probe_events = list(waiter.wait_probe_events)
                    if deadline_mono is not None:
                        remaining = deadline_mono - self._clock()
                        if remaining <= 0:
                            self._remove_waiter_locked(waiter)
                            self._notify_waiters()
                            raise TimeoutError
                        delay = remaining if delay is None else min(delay, remaining)
                    ensure_fn = getattr(self._store, "ensure_wake_listener", None)
                    if callable(ensure_fn) and self._sleep is None and not self._closed:
                        listener_active = self._wake_listener_registered
                        if listener_active:
                            active_fn = getattr(self._store, "is_wake_listener_active", None)
                            if callable(active_fn) and not active_fn():
                                listener_active = False
                                self._wake_listener_registered = False
                        if not listener_active and not self._wake_listener_ensuring:
                            self._wake_listener_ensuring = True
                            need_wake_listener = True

                if need_wake_listener:
                    registered = False
                    try:
                        ensure_fn = getattr(self._store, "ensure_wake_listener", None)
                        if callable(ensure_fn):
                            registered = bool(await ensure_fn(self._notify_waiters))
                    finally:
                        async with self._dispatch_lock:
                            self._wake_listener_ensuring = False
                            if registered and not self._closed:
                                self._wake_listener_registered = True
                    if registered and self._closed:
                        remove_fn = getattr(self._store, "remove_wake_listener", None)
                        if callable(remove_fn):
                            await remove_fn(self._notify_waiters)

                await self._wait_step(
                    waiter=waiter,
                    wake_event=wake_ev,
                    probe_events=probe_events,
                    delay=delay,
                )
        finally:
            if not returned_result:
                async with self._dispatch_lock:
                    self._remove_waiter_locked(waiter)
                    self._notify_waiters()
                # Защита от гонки отмены в момент выдачи разрешения: не оставляем
                # «висящий» permit и слот half-open пробы.
                if isinstance(waiter.result, AcquiredPermit):
                    acquired = waiter.result
                    if acquired.is_probe:
                        self._cooldown.release_probe_nowait(acquired.model)
                    await self.release(acquired, outcome="cancelled_before_send")

    async def release(
        self,
        acquired: AcquiredPermit,
        *,
        outcome: str = "released",
        actual_input_tokens: int | None = None,
    ) -> None:
        """Освободить разрешение, сверить usage, остановить heartbeat и разбудить очередь."""
        permit_id = acquired.permit.permit_id
        if permit_id in self._released_permits:
            return
        self._released_permits.add(permit_id)
        self._active_permits.pop(permit_id, None)
        if actual_input_tokens is not None:
            self._reconciled_input_tokens_total += max(0, int(actual_input_tokens))
        if outcome == "cancelled_before_send":
            self._cancelled_before_send_total += 1

        hb_task = self._heartbeats.pop(permit_id, None)
        if hb_task is not None and not hb_task.done():
            hb_task.cancel()
            await asyncio.gather(hb_task, return_exceptions=True)

        try:
            await asyncio.shield(
                self._store.release_permit(
                    permit_id,
                    holder_id=self._holder_id,
                    outcome=outcome,
                    actual_input_tokens=actual_input_tokens,
                    now=self._now_dt(),
                )
            )
        finally:
            self._notify_waiters()

    async def record_block(
        self,
        *,
        model: str,
        blocked_until: float | datetime,
        kind: str,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> datetime:
        """Распространить блокировку (429 / BYOK-401 / circuit-open) на всю область квоты."""
        scope = self._policy.resolve_scope(
            model,
            key_id=key_id,
            project_group=project_group,
        )
        self._known_scopes[scope.key] = scope
        if isinstance(blocked_until, datetime):
            target_dt = (
                blocked_until
                if blocked_until.tzinfo is not None
                else blocked_until.replace(tzinfo=UTC)
            )
        else:
            target_dt = datetime.fromtimestamp(float(blocked_until), tz=UTC)
        effective = await self._store.record_block(
            scope=scope,
            blocked_until=target_dt,
            kind=kind,
            now=self._now_dt(),
        )
        self._notify_waiters()
        return effective

    async def record_overload(
        self,
        *,
        model: str,
        threshold: int | None = None,
        cooldown_s: float | None = None,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> tuple[bool, datetime | None]:
        """Персистентно зафиксировать перегрузку 503 для области квоты."""
        scope = self._policy.resolve_scope(
            model,
            key_id=key_id,
            project_group=project_group,
        )
        self._known_scopes[scope.key] = scope
        eff_threshold = (
            max(1, int(threshold))
            if threshold is not None
            else max(1, int(getattr(self._cooldown, "_overload_threshold", 3)))
        )
        eff_cooldown = (
            float(cooldown_s)
            if cooldown_s is not None
            else float(getattr(self._cooldown, "_overload_cooldown_s", 60.0))
        )
        opened, until = await self._store.record_overload(
            scope=scope,
            threshold=eff_threshold,
            cooldown_s=eff_cooldown,
            now=self._now_dt(),
        )
        self._notify_waiters()
        return opened, until

    async def record_success(
        self,
        *,
        model: str,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> None:
        """Персистентно закрыть circuit breaker перегрузки после успешного ответа."""
        scope = self._policy.resolve_scope(
            model,
            key_id=key_id,
            project_group=project_group,
        )
        self._known_scopes[scope.key] = scope
        await self._store.record_success(scope=scope, now=self._now_dt())
        self._notify_waiters()

    async def reserve_task_budget(
        self,
        *,
        task_id: str,
        model: str,
        required_requests: int,
        estimated_input_tokens: int = 0,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> TaskReservationDecision:
        """Проверить и зарезервировать суточный бюджет для обязательных операций задачи."""
        scope = self._policy.resolve_scope(
            model,
            key_id=key_id,
            project_group=project_group,
        )
        self._known_scopes[scope.key] = scope
        decision = await self._store.reserve_task_budget(
            task_id=task_id,
            scope=scope,
            required_requests=required_requests,
            estimated_input_tokens=estimated_input_tokens,
            policy=self._policy,
            now=self._now_dt(),
        )
        if not decision.granted and self._telemetry is not None:
            next_at = (
                decision.next_available_at.timestamp()
                if decision.next_available_at is not None
                else None
            )
            self._telemetry.record(
                RouterAttemptEvent(
                    event_type="quota_cooldown",
                    operation_id=uuid4().hex[:16],
                    task_id=task_id,
                    stage="task_budget",
                    work_unit="reservation",
                    timestamp=self._wall_clock(),
                    model=model,
                    outcome=decision.reason,
                    quota_kind="rpd",
                    next_available_at=next_at,
                    quota_scope=scope.key,
                    estimated_input_tokens=max(0, int(estimated_input_tokens)),
                    quota_source="local_forecast",
                )
            )
        return decision

    async def release_task_reservation(
        self,
        *,
        task_id: str,
        model: str | None = None,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> int:
        """Освободить неиспользованный суточный резерв задачи (при завершении или отмене)."""
        scope = (
            self._policy.resolve_scope(model, key_id=key_id, project_group=project_group)
            if model is not None
            else None
        )
        released = await self._store.release_task_reservation(
            task_id=task_id,
            scope=scope,
            now=self._now_dt(),
        )
        if released > 0:
            self._notify_waiters()
        return released

    async def budget_snapshot(
        self,
        *,
        model: str,
        key_id: str | None = None,
        project_group: str | None = None,
    ) -> ScopeBudgetSnapshot:
        """Снимок локального расхода и сигналов провайдера по области квоты модели."""
        scope = self._policy.resolve_scope(
            model,
            key_id=key_id,
            project_group=project_group,
        )
        self._known_scopes[scope.key] = scope
        return await self._store.budget_snapshot(scope, now=self._now_dt())

    def diagnostics_snapshot(self) -> PacerDiagnosticsSnapshot:
        """Синхронный снимок диагностики диспетчера (очередь, ожидания, активные запросы)."""
        active_by_scope: dict[str, int] = defaultdict(int)
        for sc in self._active_permits.values():
            active_by_scope[sc.key] += 1
        avg_wait = (
            round(self._total_wait_ms / self._total_acquired, 3)
            if self._total_acquired > 0
            else 0.0
        )
        return PacerDiagnosticsSnapshot(
            wait_ms=self._total_wait_ms,
            avg_wait_ms=avg_wait,
            last_wait_ms=self._last_wait_ms,
            max_wait_ms=self._max_wait_ms,
            queue_depth=self._current_queue_depth(),
            max_queue_depth=self._max_queue_depth,
            active_inflight=len(self._active_permits),
            max_active_inflight=self._max_active_inflight,
            active_by_scope=dict(active_by_scope),
            total_acquired=self._total_acquired,
            unconfigured_scopes=tuple(sorted(self._unconfigured_scopes)),
            global_max_inflight=self._policy.global_max_inflight,
            scarce_max_inflight=self._policy.scarce_max_inflight,
            rpm_utilization=self._policy.rpm_utilization,
            tpm_utilization=self._policy.tpm_utilization,
            estimated_input_tokens_total=self._estimated_input_tokens_total,
            reconciled_input_tokens_total=self._reconciled_input_tokens_total,
            cancelled_before_send_total=self._cancelled_before_send_total,
            unconfigured_dimensions_by_scope=dict(self._unconfigured_dimensions_by_scope),
        )

    async def diagnostics_snapshot_async(self) -> PacerDiagnosticsSnapshot:
        """Снимок диагностики с актуальными счётчиками и разделением прогноза и провайдера."""
        now_dt = self._now_dt()
        snap = self.diagnostics_snapshot()
        counts = await self._store.active_counts(now=now_dt)
        local_budget_by_scope: dict[str, dict[str, Any]] = {}
        for scope_key, scope in sorted(self._known_scopes.items()):
            b = await self._store.budget_snapshot(scope, now=now_dt)
            local_budget_by_scope[scope_key] = {
                "day_key": b.day_key,
                "local_forecast": {
                    "tpm_window_used": b.tpm_window_used,
                    "effective_tpm": self._policy.effective_tpm(scope),
                    "daily_requests_used": b.daily_requests_used,
                    "daily_requests_reserved": b.daily_requests_reserved,
                    "effective_rpd": self._policy.effective_rpd(scope),
                    "production_rpd_reserve": self._policy.production_rpd_reserve_for(scope),
                },
                "provider_signals": {
                    "blocked_kind": b.blocked_kind,
                    "blocked_until": b.blocked_until.isoformat() if b.blocked_until else None,
                    "daily_provider_exhausted_until": (
                        b.daily_provider_exhausted_until.isoformat()
                        if b.daily_provider_exhausted_until
                        else None
                    ),
                    "overload_failures": b.overload_failures,
                    "overload_open_until": (
                        b.overload_open_until.isoformat() if b.overload_open_until else None
                    ),
                    "probe_active": b.probe_active,
                },
            }
        return PacerDiagnosticsSnapshot(
            wait_ms=snap.wait_ms,
            avg_wait_ms=snap.avg_wait_ms,
            last_wait_ms=snap.last_wait_ms,
            max_wait_ms=snap.max_wait_ms,
            queue_depth=snap.queue_depth,
            max_queue_depth=snap.max_queue_depth,
            active_inflight=counts.global_inflight,
            max_active_inflight=max(snap.max_active_inflight, counts.global_inflight),
            active_by_scope=counts.inflight_by_scope,
            total_acquired=snap.total_acquired,
            unconfigured_scopes=snap.unconfigured_scopes,
            global_max_inflight=snap.global_max_inflight,
            scarce_max_inflight=snap.scarce_max_inflight,
            rpm_utilization=snap.rpm_utilization,
            tpm_utilization=snap.tpm_utilization,
            estimated_input_tokens_total=snap.estimated_input_tokens_total,
            reconciled_input_tokens_total=snap.reconciled_input_tokens_total,
            cancelled_before_send_total=snap.cancelled_before_send_total,
            unconfigured_dimensions_by_scope=snap.unconfigured_dimensions_by_scope,
            local_budget_by_scope=local_budget_by_scope,
        )

    async def aclose(self) -> None:
        """Остановить все фоновые heartbeat-задачи и LISTEN-подписку при завершении приложения."""
        self._closed = True
        tasks = list(self._heartbeats.values())
        self._heartbeats.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._wake_listener_registered = False
        remove_fn = getattr(self._store, "remove_wake_listener", None)
        if callable(remove_fn):
            await remove_fn(self._notify_waiters)
