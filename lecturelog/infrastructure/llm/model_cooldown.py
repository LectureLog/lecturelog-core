from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
_PACIFIC = ZoneInfo("America/Los_Angeles")


@dataclass(frozen=True)
class CooldownBlock:
    """Ближайшая блокировка среди кандидатов, когда все модели остывают."""

    model: str
    kind: str
    blocked_until: float
    remaining_seconds: float


def seconds_until_pacific_midnight(epoch: float) -> float:
    """Секунды до ближайшей полуночи по America/Los_Angeles с учётом DST."""
    now = datetime.fromtimestamp(epoch, tz=_PACIFIC)
    tomorrow = now.date() + timedelta(days=1)
    midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=_PACIFIC)
    # Вычитание datetime с одинаковым tzinfo даёт наивную "wall-clock" разницу
    # и игнорирует смену UTC-смещения в день перехода DST (ошибка ~1ч).
    # Считаем через абсолютное время (unix timestamp), чтобы DST учитывался верно.
    return midnight.timestamp() - now.timestamp()


class ModelCooldown:
    """Process-wide реактивный cooldown моделей при 429/BYOK-401 и circuit breaker при 503.

    acquire(models) возвращает первую доступную модель списка (порядок = приоритет).
    Если все модели заблокированы — ждёт до разрешённого момента и повторно
    проверяет состояние перед выдачей (заблокированная модель никогда не
    выдаётся досрочно).

    Для временной перегрузки (503 / error payload в HTTP 200):
    - Одиночный отказ (< overload_threshold) не закрывает модель для остальных.
    - Серия отказов (>= overload_threshold) открывает circuit на overload_cooldown_s.
    - После истечения cooldown модель переходит в half-open: одновременно
      допускается ровно одна проба восстановления (single probe).
    """

    def __init__(
        self,
        time_func: Callable[[], float] | None = None,
        sleep_func: Callable[[float], Awaitable[None]] | None = None,
        *,
        max_unknown_probes: int = 3,
        unknown_base_ttl_s: float = 60.0,
        unknown_max_ttl_s: float = 600.0,
        overload_threshold: int = 3,
        overload_cooldown_s: float = 60.0,
    ) -> None:
        self._time = time_func or time.time
        self._sleep = sleep_func
        self._max_unknown_probes = max(1, int(max_unknown_probes))
        self._unknown_base_ttl_s = float(unknown_base_ttl_s)
        self._unknown_max_ttl_s = float(unknown_max_ttl_s)
        self._overload_threshold = max(1, int(overload_threshold))
        self._overload_cooldown_s = float(overload_cooldown_s)
        self._blocked_until: dict[str, float] = defaultdict(float)
        self._blocked_kind: dict[str, str] = {}
        self._unknown_strikes: dict[str, int] = defaultdict(int)
        self._overload_failures: dict[str, int] = defaultdict(int)
        self._overload_open_until: dict[str, float] = defaultdict(float)
        self._half_open_probing: set[str] = set()
        self._probe_events: dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()

    def _effective_blocked_until(self, model: str) -> float:
        return max(self._blocked_until[model], self._overload_open_until[model])

    def _effective_blocked_kind(self, model: str) -> str:
        if self._overload_open_until[model] > self._blocked_until[model]:
            return "upstream_5xx"
        return self._blocked_kind.get(model, "unknown")

    def _release_probe_locked(self, model: str) -> None:
        self._half_open_probing.discard(model)
        event = self._probe_events.pop(model, None)
        if event is not None:
            event.set()

    def _try_pick_locked(self, model: str, now: float) -> tuple[str, bool] | None:
        if now < self._effective_blocked_until(model):
            return None
        if model in self._half_open_probing:
            return None
        if self._overload_failures.get(model, 0) >= self._overload_threshold:
            self._half_open_probing.add(model)
            self._probe_events[model] = asyncio.Event()
            return (model, True)
        return (model, False)

    def _build_block_locked(self, candidates: list[str], now: float) -> CooldownBlock | None:
        non_probing = [m for m in candidates if m not in self._half_open_probing]
        if not non_probing:
            return None
        non_exhausted = [
            m
            for m in non_probing
            if not (
                self._effective_blocked_kind(m) == "unknown"
                and self._unknown_strikes[m] >= self._max_unknown_probes
            )
        ]
        pool = non_exhausted or non_probing
        soonest_model = pool[0]
        soonest_at = float("inf")
        for m in pool:
            until = self._effective_blocked_until(m)
            if until < soonest_at:
                soonest_model = m
                soonest_at = until
        return CooldownBlock(
            model=soonest_model,
            kind=self._effective_blocked_kind(soonest_model),
            blocked_until=soonest_at,
            remaining_seconds=max(0.0, soonest_at - now),
        )

    async def try_acquire_with_probe(
        self,
        models: list[str],
        *,
        exclude: set[str] | None = None,
        preferred: str | None = None,
    ) -> tuple[tuple[str, bool] | None, CooldownBlock | None, list[asyncio.Event]]:
        """Атомарно выбрать свободную модель (с флагом пробы), CooldownBlock или события проб."""
        if not models:
            # Пустой список моделей — ошибка вызывающего кода, а не повод
            # падать необработанным IndexError глубоко внутри.
            raise ValueError("models must not be empty")
        candidates = [m for m in models if not exclude or m not in exclude]
        if not candidates:
            candidates = list(models)
        async with self._lock:
            now = self._time()
            if preferred is not None and preferred in candidates:
                picked = self._try_pick_locked(preferred, now)
                if picked is not None:
                    return picked, None, []

            for m in candidates:
                picked = self._try_pick_locked(m, now)
                if picked is not None:
                    return picked, None, []

            block = self._build_block_locked(candidates, now)
            if block is not None:
                return None, block, []

            # Все кандидаты прямо сейчас выполняют пробу восстановления:
            # возвращаем события завершения проб, чтобы не слать вторую параллельно.
            wait_events = [self._probe_events[m] for m in candidates if m in self._probe_events]
            return None, None, wait_events

    async def wait_for_probe(
        self,
        wait_events: list[asyncio.Event],
        *,
        timeout_s: float | None = None,
    ) -> None:
        """Дождаться завершения любой активной half-open пробы в пределах timeout_s."""
        if not wait_events:
            return
        if timeout_s is not None and timeout_s <= 0:
            raise TimeoutError
        wait_tasks = [asyncio.create_task(ev.wait()) for ev in wait_events]
        try:
            done, _pending = await asyncio.wait(
                wait_tasks,
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in wait_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*wait_tasks, return_exceptions=True)
        if not done:
            raise TimeoutError

    async def try_acquire(self, models: list[str]) -> tuple[str | None, CooldownBlock | None]:
        """Атомарно выбрать свободную модель или вернуть ближайший CooldownBlock без сна."""
        picked, block, _wait_events = await self.try_acquire_with_probe(models)
        if picked is not None:
            return picked[0], None
        return None, block

    async def acquire_with_probe(
        self,
        models: list[str],
        *,
        exclude: set[str] | None = None,
        preferred: str | None = None,
        wait_timeout_s: float | None = None,
    ) -> tuple[str, bool]:
        if not models:
            # Пустой список моделей — ошибка вызывающего кода, а не повод
            # падать необработанным IndexError глубоко внутри.
            raise ValueError("models must not be empty")
        candidates = [m for m in models if not exclude or m not in exclude]
        if not candidates:
            candidates = list(models)

        deadline = self._time() + wait_timeout_s if wait_timeout_s is not None else None

        while True:
            picked, block, wait_events = await self.try_acquire_with_probe(
                models, exclude=exclude, preferred=preferred
            )
            if picked is not None:
                return picked

            if block is not None:
                if deadline is not None:
                    remaining = deadline - self._time()
                    if remaining <= 0 or block.remaining_seconds >= remaining:
                        raise TimeoutError
                sleep_fn = self._sleep or asyncio.sleep
                await sleep_fn(block.remaining_seconds)
                continue

            if not wait_events:
                return (candidates[0], False)
            remaining = None
            if deadline is not None:
                remaining = deadline - self._time()
            await self.wait_for_probe(wait_events, timeout_s=remaining)

    async def acquire(self, models: list[str]) -> str:
        model, _is_probe = await self.acquire_with_probe(models)
        return model

    async def next_available(self, models: list[str]) -> CooldownBlock | None:
        """Вернуть ближайшую разблокировку (без захвата пробы), если все модели заняты."""
        if not models:
            raise ValueError("models must not be empty")
        async with self._lock:
            now = self._time()
            for m in models:
                if now >= self._effective_blocked_until(m) and m not in self._half_open_probing:
                    return None
            return self._build_block_locked(models, now)

    async def seconds_until_free(self, models: list[str]) -> float:
        """Сколько ждать, пока освободится хотя бы одна модель списка (0 — уже есть)."""
        block = await self.next_available(models)
        return 0.0 if block is None else block.remaining_seconds

    async def mark_rate_limited(
        self,
        model: str,
        ttl: float,
        *,
        kind: str = "unknown",
    ) -> float:
        """Заблокировать модель не короче существующего запрета и вернуть итоговый TTL."""
        async with self._lock:
            now = self._time()
            self._release_probe_locked(model)
            if kind == "unknown":
                self._unknown_strikes[model] += 1
                strikes = self._unknown_strikes[model]
                exp_ttl = min(
                    self._unknown_max_ttl_s,
                    self._unknown_base_ttl_s * (2 ** min(strikes - 1, 20)),
                )
                effective_ttl = max(float(ttl), exp_ttl)
            else:
                if kind in ("rpm", "tpm", "rpd"):
                    self._unknown_strikes[model] = 0
                effective_ttl = max(0.0, float(ttl))

            new_until = now + effective_ttl
            if new_until > self._blocked_until[model]:
                self._blocked_until[model] = new_until
                self._blocked_kind[model] = kind
            return max(0.0, self._blocked_until[model] - now)

    async def mark_success(self, model: str) -> None:
        """Успешный ответ сбрасывает счётчик неизвестных 429-проб и overload circuit breaker."""
        async with self._lock:
            self._unknown_strikes[model] = 0
            self._overload_failures.pop(model, None)
            self._overload_open_until.pop(model, None)
            self._release_probe_locked(model)

    async def record_success(self, model: str) -> None:
        """Успешный ответ закрывает circuit breaker и сбрасывает счётчики отказов."""
        await self.mark_success(model)

    async def record_overload(self, model: str, *, cooldown_s: float | None = None) -> bool:
        """Зафиксировать перегрузку модели; вернуть True, если открылся circuit breaker."""
        async with self._lock:
            was_probing = model in self._half_open_probing
            self._release_probe_locked(model)
            self._overload_failures[model] += 1
            if was_probing or self._overload_failures[model] >= self._overload_threshold:
                ttl = self._overload_cooldown_s if cooldown_s is None else float(cooldown_s)
                self._overload_open_until[model] = max(
                    self._overload_open_until[model], self._time() + ttl
                )
                return True
            return False

    def release_probe_nowait(self, model: str) -> None:
        """Синхронно освободить слот half-open пробы (безопасно при CancelledError)."""
        self._release_probe_locked(model)

    async def release_probe(self, model: str) -> None:
        """Освободить слот half-open пробы при отмене или не-перегрузочном отказе."""
        self._release_probe_locked(model)

    async def unknown_probes_exhausted(self, model: str) -> bool:
        async with self._lock:
            return self._unknown_strikes[model] >= self._max_unknown_probes

    def now(self) -> float:
        return self._time()

    def seconds_to_midnight(self) -> float:
        return seconds_until_pacific_midnight(self._time())
