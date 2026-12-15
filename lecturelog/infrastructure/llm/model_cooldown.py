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
    """Process-wide реактивный cooldown моделей при 429/5xx/BYOK-401.

    acquire(models) возвращает первую доступную модель списка (порядок = приоритет).
    Если все модели заблокированы — ждёт до разрешённого момента и повторно
    проверяет состояние перед выдачей (заблокированная модель никогда не
    выдаётся досрочно).
    """

    def __init__(
        self,
        time_func: Callable[[], float] | None = None,
        sleep_func: Callable[[float], Awaitable[None]] | None = None,
        *,
        max_unknown_probes: int = 3,
        unknown_base_ttl_s: float = 60.0,
        unknown_max_ttl_s: float = 600.0,
    ) -> None:
        self._time = time_func or time.time
        self._sleep = sleep_func
        self._max_unknown_probes = max(1, int(max_unknown_probes))
        self._unknown_base_ttl_s = float(unknown_base_ttl_s)
        self._unknown_max_ttl_s = float(unknown_max_ttl_s)
        self._blocked_until: dict[str, float] = defaultdict(float)
        self._blocked_kind: dict[str, str] = {}
        self._unknown_strikes: dict[str, int] = defaultdict(int)
        self._lock = asyncio.Lock()

    async def try_acquire(self, models: list[str]) -> tuple[str | None, CooldownBlock | None]:
        """Атомарно выбрать свободную модель или вернуть ближайший CooldownBlock без сна."""
        if not models:
            # Пустой список моделей — ошибка вызывающего кода, а не повод
            # падать необработанным IndexError глубоко внутри.
            raise ValueError("models must not be empty")
        async with self._lock:
            now = self._time()
            for m in models:
                if now >= self._blocked_until[m]:
                    return m, None

            non_exhausted = [
                m
                for m in models
                if not (
                    self._blocked_kind.get(m) == "unknown"
                    and self._unknown_strikes[m] >= self._max_unknown_probes
                )
            ]
            pool = non_exhausted or models
            soonest_model = pool[0]
            soonest_at = float("inf")
            for m in pool:
                if self._blocked_until[m] < soonest_at:
                    soonest_model = m
                    soonest_at = self._blocked_until[m]
            return None, CooldownBlock(
                model=soonest_model,
                kind=self._blocked_kind.get(soonest_model, "unknown"),
                blocked_until=soonest_at,
                remaining_seconds=max(0.0, soonest_at - now),
            )

    async def acquire(self, models: list[str]) -> str:
        if not models:
            # Пустой список моделей — ошибка вызывающего кода, а не повод
            # падать необработанным IndexError глубоко внутри.
            raise ValueError("models must not be empty")
        while True:
            model, block = await self.try_acquire(models)
            if model is not None:
                return model
            assert block is not None
            sleep_fn = self._sleep or asyncio.sleep
            await sleep_fn(block.remaining_seconds)

    async def next_available(self, models: list[str]) -> CooldownBlock | None:
        """Вернуть ближайшую разблокировку, если все модели заняты, иначе None."""
        _model, block = await self.try_acquire(models)
        return block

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
        async with self._lock:
            self._unknown_strikes[model] = 0

    async def unknown_probes_exhausted(self, model: str) -> bool:
        async with self._lock:
            return self._unknown_strikes[model] >= self._max_unknown_probes

    def now(self) -> float:
        return self._time()

    def seconds_to_midnight(self) -> float:
        return seconds_until_pacific_midnight(self._time())
