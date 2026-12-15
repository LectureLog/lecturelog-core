import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from lecturelog.infrastructure.llm.model_cooldown import (
    CooldownBlock,
    ModelCooldown,
    seconds_until_pacific_midnight,
)

_PACIFIC = ZoneInfo("America/Los_Angeles")


class FakeClock:
    def __init__(self) -> None:
        self.t = 1_700_000_000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s

    async def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


@pytest.mark.asyncio
async def test_acquire_returns_first_model():
    cd = ModelCooldown(time_func=FakeClock())
    assert await cd.acquire(["A", "B"]) == "A"


@pytest.mark.asyncio
async def test_cooldown_skips_to_next_model():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock)
    await cd.mark_rate_limited("A", ttl=30.0, kind="rpm")
    assert await cd.acquire(["A", "B"]) == "B"  # A остывает, B сразу доступна
    clock.advance(31)
    assert await cd.acquire(["A", "B"]) == "A"  # остыла


@pytest.mark.asyncio
async def test_all_cooling_waits_until_free_and_never_returns_early():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock, sleep_func=clock.sleep)
    await cd.mark_rate_limited("A", ttl=10.0, kind="rpm")
    await cd.mark_rate_limited("B", ttl=50.0, kind="tpm")

    block = await cd.next_available(["A", "B"])
    assert isinstance(block, CooldownBlock)
    assert block.model == "A"
    assert block.kind == "rpm"
    assert block.remaining_seconds == 10.0
    assert block.blocked_until == clock.t + 10.0

    picked = await cd.acquire(["A", "B"])
    assert picked == "A"
    assert clock.slept == [10.0]


@pytest.mark.asyncio
async def test_acquire_rechecks_state_after_wake_when_cooldown_extended():
    clock = FakeClock()
    cd: ModelCooldown

    async def extending_sleep(delay: float) -> None:
        clock.slept.append(delay)
        clock.t += delay
        if len(clock.slept) == 1:
            # Пока ждали A, другой поток продлил блокировку A до +25s.
            await cd.mark_rate_limited("A", ttl=25.0, kind="rpm")

    cd = ModelCooldown(time_func=clock, sleep_func=extending_sleep)
    await cd.mark_rate_limited("A", ttl=10.0, kind="rpm")

    picked = await cd.acquire(["A"])
    assert picked == "A"
    assert clock.slept == [10.0, 25.0]


@pytest.mark.asyncio
async def test_acquire_wait_is_cancellable_and_other_model_stays_available():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock)
    await cd.mark_rate_limited("A", ttl=60.0, kind="rpm")

    # Незатронутая модель C остаётся сразу доступной.
    assert await cd.acquire(["C"]) == "C"

    task = asyncio.create_task(cd.acquire(["A"]))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_longer_rpd_ban_is_never_shortened_by_late_short_failure():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock)
    rpd_ttl = 36000.0
    await cd.mark_rate_limited("A", ttl=rpd_ttl, kind="rpd")

    # Поздний короткий 503 или rpm не должен сокращать суточный запрет и менять kind.
    await cd.mark_rate_limited("A", ttl=60.0, kind="upstream_5xx")
    await cd.mark_rate_limited("A", ttl=15.0, kind="rpm")

    block = await cd.next_available(["A"])
    assert block is not None
    assert block.kind == "rpd"
    assert block.remaining_seconds == rpd_ttl


@pytest.mark.asyncio
async def test_unknown_429_policy_starts_at_60s_escalates_and_bounds_probes():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock, max_unknown_probes=3)

    ttl1 = await cd.mark_rate_limited("A", ttl=60.0, kind="unknown")
    assert ttl1 == 60.0
    assert not await cd.unknown_probes_exhausted("A")

    clock.advance(60.0)
    ttl2 = await cd.mark_rate_limited("A", ttl=60.0, kind="unknown")
    assert ttl2 == 120.0
    assert not await cd.unknown_probes_exhausted("A")

    clock.advance(120.0)
    ttl3 = await cd.mark_rate_limited("A", ttl=60.0, kind="unknown")
    assert ttl3 == 240.0
    assert await cd.unknown_probes_exhausted("A")
    # Никогда не превращается в суточный запрет.
    assert ttl3 < 3600.0

    # Успешный ответ сбрасывает счётчик неизвестных проб.
    await cd.mark_success("A")
    assert not await cd.unknown_probes_exhausted("A")
    clock.advance(240.0)
    ttl_after_reset = await cd.mark_rate_limited("A", ttl=60.0, kind="unknown")
    assert ttl_after_reset == 60.0


@pytest.mark.asyncio
async def test_acquire_empty_models_raises_value_error():
    cd = ModelCooldown(time_func=FakeClock())
    with pytest.raises(ValueError):
        await cd.acquire([])


def test_seconds_until_pacific_midnight_spring_dst():
    # 2026-03-08 00:30 PT — переход на летнее время (DST spring-forward).
    epoch = datetime(2026, 3, 8, 0, 30, tzinfo=_PACIFIC).timestamp()
    assert seconds_until_pacific_midnight(epoch) == 81000.0


def test_seconds_until_pacific_midnight_fall_dst():
    # 2026-11-01 00:30 PT — переход с летнего времени (DST fall-back).
    epoch = datetime(2026, 11, 1, 0, 30, tzinfo=_PACIFIC).timestamp()
    assert seconds_until_pacific_midnight(epoch) == 88200.0
