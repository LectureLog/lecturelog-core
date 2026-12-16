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


@pytest.mark.asyncio
async def test_single_overload_does_not_open_circuit_for_other_callers():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock, overload_threshold=3, overload_cooldown_s=60.0)
    opened = await cd.record_overload("A")
    assert opened is False
    # Другие разделы продолжают брать основную модель A, не уходя всей группой на B.
    assert await cd.acquire(["A", "B"]) == "A"
    model, is_probe = await cd.acquire_with_probe(["A", "B"], preferred="A")
    assert (model, is_probe) == ("A", False)


@pytest.mark.asyncio
async def test_series_of_overloads_opens_circuit_and_allows_only_single_half_open_probe():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock, overload_threshold=3, overload_cooldown_s=60.0)
    assert await cd.record_overload("A") is False
    assert await cd.record_overload("A") is False
    assert await cd.record_overload("A") is True

    # Пока открыт circuit — все идут на B.
    assert await cd.acquire(["A", "B"]) == "B"
    assert await cd.seconds_until_free(["A"]) == 60.0

    # После истечения cooldown — half-open: допускается ровно ОДНА проба восстановления на A.
    clock.advance(60.0)
    first_model, first_probe = await cd.acquire_with_probe(["A", "B"])
    assert (first_model, first_probe) == ("A", True)

    # Второй одновременный вызов не получает вторую пробу на A — идёт на B.
    second_model, second_probe = await cd.acquire_with_probe(["A", "B"])
    assert (second_model, second_probe) == ("B", False)

    # При успехе пробы circuit закрывается — A снова доступна для всех.
    await cd.record_success("A")
    third_model, third_probe = await cd.acquire_with_probe(["A", "B"])
    assert (third_model, third_probe) == ("A", False)


@pytest.mark.asyncio
async def test_failed_half_open_probe_reopens_circuit():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock, overload_threshold=2, overload_cooldown_s=30.0)
    await cd.record_overload("A")
    await cd.record_overload("A")
    clock.advance(30.0)

    model, is_probe = await cd.acquire_with_probe(["A", "B"])
    assert (model, is_probe) == ("A", True)

    # Проба снова получила перегрузку -> circuit вновь открывается на 30s.
    reopened = await cd.record_overload("A")
    assert reopened is True
    assert await cd.acquire(["A", "B"]) == "B"
    assert await cd.seconds_until_free(["A"]) == 30.0


@pytest.mark.asyncio
async def test_release_probe_frees_slot_without_closing_circuit():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock, overload_threshold=2, overload_cooldown_s=30.0)
    await cd.record_overload("A")
    await cd.record_overload("A")
    clock.advance(30.0)

    model, is_probe = await cd.acquire_with_probe(["A", "B"])
    assert (model, is_probe) == ("A", True)

    # Отмена/таймаут пробы освобождает слот, но не сбрасывает half-open.
    await cd.release_probe("A")
    next_model, next_probe = await cd.acquire_with_probe(["A", "B"])
    assert (next_model, next_probe) == ("A", True)


@pytest.mark.asyncio
async def test_local_exclude_skips_model_without_blocking_other_callers():
    clock = FakeClock()
    cd = ModelCooldown(time_func=clock)
    model, is_probe = await cd.acquire_with_probe(["A", "B"], exclude={"A"})
    assert (model, is_probe) == ("B", False)
    # Для других вызовов A остаётся здоровой.
    assert await cd.acquire(["A", "B"]) == "A"
