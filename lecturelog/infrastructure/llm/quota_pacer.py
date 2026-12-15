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
from lecturelog.infrastructure.llm.quota_store import QuotaPacingStore, QuotaPermit
from lecturelog.infrastructure.llm.telemetry import (
    ActiveOperation,
    RouterAttemptEvent,
    RouterTelemetrySink,
)

logger = logging.getLogger(__name__)

_DEFAULT_PERMIT_TTL_S = 30.0
_DEFAULT_HEARTBEAT_INTERVAL_S = 10.0
_DEFAULT_POLL_INTERVAL_S = 0.1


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


@dataclass(frozen=True)
class QuotaAcquireBlocked:
    """Все разрешённые модели заблокированы дольше допустимого ожидания."""

    block: CooldownBlock
    unknown_probes_exhausted: bool = False
    wait_ms: float = 0.0
    queue_depth: int = 0
    active_inflight: int = 0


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

        self._dispatch_lock = asyncio.Lock()
        self._wake_event = asyncio.Event()
        self._waiter_seq = 0
        self._queues_by_task: dict[str, deque[_Waiter]] = {}
        self._rr_order: deque[str] = deque()

        self._heartbeats: dict[str, asyncio.Task[None]] = {}
        self._active_permits: dict[str, QuotaScope] = {}
        self._released_permits: set[str] = set()

        # Диагностические агрегаты (без task_id и секретов).
        self._warned_unconfigured_scopes: set[str] = set()
        self._unconfigured_scopes: set[str] = set()
        self._total_acquired: int = 0
        self._total_wait_ms: float = 0.0
        self._last_wait_ms: float = 0.0
        self._max_wait_ms: float = 0.0
        self._max_queue_depth: int = 0
        self._max_active_inflight: int = 0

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
        old = self._wake_event
        self._wake_event = asyncio.Event()
        old.set()

    def _enqueue_locked(self, waiter: _Waiter) -> None:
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
        if self._policy.is_configured(scope):
            return
        self._unconfigured_scopes.add(scope.key)
        if scope.key not in self._warned_unconfigured_scopes:
            self._warned_unconfigured_scopes.add(scope.key)
            logger.warning(
                "Лимит квоты не настроен для области %s (project_group=%s, model_group=%s): "
                "применяется консервативный предел max_inflight=%d без автоматического "
                "повышения нагрузки",
                scope.key,
                scope.project_group,
                scope.model_group,
                self._policy.max_inflight_for(scope),
            )
        if scope.key not in waiter.diagnosed_unconfigured:
            waiter.diagnosed_unconfigured.add(scope.key)
            if waiter.operation is not None:
                waiter.operation.record_unconfigured_quota_scope(
                    model=model,
                    quota_scope=scope.key,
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
                    )
                )

    def _start_heartbeat(self, permit: QuotaPermit) -> None:
        if self._heartbeat_interval_s is None:
            return
        interval = self._heartbeat_interval_s

        async def _beat() -> None:
            try:
                while True:
                    sleep_fn = self._sleep or asyncio.sleep
                    await sleep_fn(interval)
                    if permit.permit_id in self._released_permits:
                        return
                    renewed = await self._store.renew_permit(
                        permit.permit_id,
                        holder_id=self._holder_id,
                        ttl_s=self._permit_ttl_s,
                        now=self._now_dt(),
                    )
                    if not renewed:
                        return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug(
                    "Не удалось продлить временное разрешение %s (scope=%s)",
                    permit.permit_id,
                    permit.scope.key,
                    exc_info=True,
                )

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
        probe_events: list[asyncio.Event] = []
        non_block_waits: list[tuple[str, float]] = []
        saw_global_full = False
        last_global_inflight = len(self._active_permits)

        for model in ordered:
            scope = self._policy.resolve_scope(
                model,
                key_id=waiter.key_id,
                project_group=waiter.project_group,
            )
            self._diagnose_unconfigured_scope(scope, model=model, waiter=waiter)

            if type(self._cooldown).acquire is not ModelCooldown.acquire:
                picked_model, is_probe = await self._cooldown.acquire([model]), False
            else:
                picked, cd_block, wait_events = await self._cooldown.try_acquire_with_probe([model])
                if cd_block is not None:
                    blocks.append(cd_block)
                    continue
                if picked is None:
                    probe_events.extend(wait_events)
                    continue
                picked_model, is_probe = picked

            decision = await self._store.try_acquire(
                scope=scope,
                model=picked_model,
                holder_id=self._holder_id,
                policy=self._policy,
                permit_ttl_s=self._permit_ttl_s,
                task_id=waiter.task_id,
                stage=waiter.stage,
                now=now_dt,
            )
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
                self._start_heartbeat(decision.permit)

                acquired = AcquiredPermit(
                    model=picked_model,
                    scope=scope,
                    permit=decision.permit,
                    is_probe=is_probe,
                    wait_ms=wait_ms,
                    queue_depth=observed_q,
                    active_inflight=decision.global_inflight,
                    scope_inflight=decision.scope_inflight,
                )
                if waiter.operation is not None:
                    waiter.operation.record_quota_pacing(
                        model=picked_model,
                        quota_scope=scope.key,
                        wait_ms=wait_ms,
                        queue_depth=observed_q,
                        active_inflight=decision.global_inflight,
                        outcome="granted",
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
                        )
                    )
                waiter.result = acquired
                waiter.ready_event.set()
                return "granted"

            if is_probe:
                self._cooldown.release_probe_nowait(picked_model)

            if decision.reason == "blocked" and decision.blocked_until is not None:
                blocks.append(
                    CooldownBlock(
                        model=picked_model,
                        kind=decision.blocked_kind or "unknown",
                        blocked_until=decision.blocked_until.timestamp(),
                        remaining_seconds=decision.wait_seconds,
                    )
                )
                continue

            non_block_waits.append((decision.reason, decision.wait_seconds))
            if decision.reason == "global_inflight":
                saw_global_full = True
                break

        # Ни один кандидат не смог получить разрешение прямо сейчас.
        current_q = self._current_queue_depth()
        waiter.observed_queue_depth = max(waiter.observed_queue_depth, current_q)
        self._max_queue_depth = max(self._max_queue_depth, current_q)

        if len(blocks) == len(ordered) and not probe_events and not non_block_waits:
            soonest, all_unknown_exhausted = await self._pick_soonest_block(blocks)
            wait_ms = round(max(0.0, (now_mono - waiter.enqueued_monotonic) * 1000.0), 3)
            if all_unknown_exhausted:
                self._remove_waiter_locked(waiter)
                waiter.result = QuotaAcquireBlocked(
                    block=soonest,
                    unknown_probes_exhausted=True,
                    wait_ms=wait_ms,
                    queue_depth=waiter.observed_queue_depth,
                    active_inflight=last_global_inflight,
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
                    )
                    waiter.ready_event.set()
                    return "resolved"
            waiter.next_wait_s = max(0.0, soonest.remaining_seconds)
            waiter.wait_probe_events = []
            return "waiting"

        wait_candidates: list[float] = [b.remaining_seconds for b in blocks]
        for reason, raw_wait in non_block_waits:
            if reason in ("global_inflight", "scope_inflight"):
                wait_candidates.append(min(max(0.0, raw_wait), self._poll_interval_s))
            else:
                wait_candidates.append(max(0.0, raw_wait))

        waiter.next_wait_s = min(wait_candidates) if wait_candidates else None
        waiter.wait_probe_events = probe_events
        return "global_full" if saw_global_full else "waiting"

    async def _dispatch_once_locked(self) -> None:
        while True:
            made_progress = False
            global_full = False
            now_mono = self._clock()
            now_dt = self._now_dt()
            for task_key in list(self._rr_order):
                queue = self._queues_by_task.get(task_key)
                if not queue:
                    continue
                for waiter in list(queue):
                    status = await self._try_serve_waiter_locked(waiter, now_mono, now_dt)
                    if status == "granted":
                        made_progress = True
                        self._rotate_task_to_back_locked(task_key)
                        break
                    if status == "resolved":
                        made_progress = True
                        break
                    if status == "global_full":
                        global_full = True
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
    ) -> AcquiredPermit | QuotaAcquireBlocked:
        """Получить разрешение на отправку одного запроса с учётом темпа, лимитов и очереди."""
        if not models:
            raise ValueError("models must not be empty")

        now_mono = self._clock()
        deadline_mono = now_mono + wait_timeout_s if wait_timeout_s is not None else None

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
            )
            self._enqueue_locked(waiter)

        returned_result = False
        try:
            while True:
                async with self._dispatch_lock:
                    if not waiter.ready_event.is_set():
                        await self._dispatch_once_locked()
                    if waiter.ready_event.is_set():
                        if waiter.error is not None:
                            raise waiter.error
                        assert waiter.result is not None
                        returned_result = True
                        return waiter.result

                    wake_ev = self._wake_event
                    delay = waiter.next_wait_s
                    probe_events = list(waiter.wait_probe_events)
                    if deadline_mono is not None:
                        remaining = deadline_mono - self._clock()
                        if remaining <= 0:
                            self._remove_waiter_locked(waiter)
                            self._notify_waiters()
                            raise TimeoutError
                        delay = remaining if delay is None else min(delay, remaining)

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
                    await self.release(acquired, outcome="cancelled")

    async def release(
        self,
        acquired: AcquiredPermit,
        *,
        outcome: str = "released",
    ) -> None:
        """Освободить временное разрешение, остановить heartbeat и разбудить очередь."""
        permit_id = acquired.permit.permit_id
        if permit_id in self._released_permits:
            return
        self._released_permits.add(permit_id)
        self._active_permits.pop(permit_id, None)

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
                    now=self._now_dt(),
                )
            )
        except asyncio.CancelledError:
            asyncio.create_task(
                self._store.release_permit(
                    permit_id,
                    holder_id=self._holder_id,
                    outcome=outcome,
                    now=self._now_dt(),
                )
            )
            raise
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
        )

    async def diagnostics_snapshot_async(self) -> PacerDiagnosticsSnapshot:
        """Снимок диагностики с актуальными счётчиками активных разрешений из хранилища."""
        snap = self.diagnostics_snapshot()
        counts = await self._store.active_counts(now=self._now_dt())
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
        )

    async def aclose(self) -> None:
        """Остановить все фоновые heartbeat-задачи при завершении приложения."""
        tasks = list(self._heartbeats.values())
        self._heartbeats.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
