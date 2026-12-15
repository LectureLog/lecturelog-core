from __future__ import annotations

import asyncio
import gc

import pytest

from lecturelog.application.error_classifier import classify_error, primary_exception
from lecturelog.domain.enums import ErrorCode
from lecturelog.infrastructure.concurrency import run_bounded_stage


@pytest.mark.asyncio
async def test_run_bounded_stage_respects_concurrency_and_order() -> None:
    active = 0
    max_active = 0
    started: list[int] = []

    async def worker(item: int) -> int:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        started.append(item)
        await asyncio.sleep(0.01)
        active -= 1
        return item * 10

    done_items: list[tuple[int, int]] = []

    async def on_done(item: int, result: int) -> None:
        done_items.append((item, result))

    results = await run_bounded_stage(
        [1, 2, 3, 4, 5],
        worker,
        concurrency=2,
        on_item_done=on_done,
    )

    assert results == [10, 20, 30, 40, 50]
    assert max_active <= 2
    assert len(done_items) == 5
    assert sorted(done_items) == [(1, 10), (2, 20), (3, 30), (4, 40), (5, 50)]


@pytest.mark.asyncio
async def test_run_bounded_stage_empty_items() -> None:
    called = False

    async def worker(item: int) -> int:
        nonlocal called
        called = True
        return item

    assert await run_bounded_stage([], worker, concurrency=3) == []
    assert not called


@pytest.mark.asyncio
async def test_run_bounded_stage_fail_fast_cancels_and_drains_without_unretrieved() -> None:
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled.append(dict(ctx)))

    started: list[int] = []
    in_flight_cancelled = False
    drained = False
    gate = asyncio.Event()

    async def worker(item: int) -> int:
        nonlocal in_flight_cancelled, drained
        started.append(item)
        if item == 0:
            await gate.wait()
            raise RuntimeError("boom-primary")
        if item == 1:
            gate.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                in_flight_cancelled = True
                await asyncio.sleep(0)
                drained = True
                raise
        return item

    try:
        with pytest.raises(RuntimeError, match="boom-primary"):
            await run_bounded_stage([0, 1, 2, 3, 4], worker, concurrency=2)

        gc.collect()
        await asyncio.sleep(0)
        assert started == [0, 1]
        assert in_flight_cancelled is True
        assert drained is True
        assert unhandled == []
    finally:
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_run_bounded_stage_stops_when_on_item_done_fails() -> None:
    started: list[int] = []
    cancelled_other = False
    other_started = asyncio.Event()

    async def worker(item: int) -> int:
        nonlocal cancelled_other
        started.append(item)
        if item == 0:
            await other_started.wait()
            return 0
        if item == 1:
            other_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled_other = True
                raise
        return item

    async def on_done(item: int, _res: int) -> None:
        if item == 0:
            raise ValueError("progress-callback-failed")

    with pytest.raises(ValueError, match="progress-callback-failed"):
        await run_bounded_stage(
            [0, 1, 2, 3],
            worker,
            concurrency=2,
            on_item_done=on_done,
        )

    assert started == [0, 1]
    assert cancelled_other is True


@pytest.mark.asyncio
async def test_run_bounded_stage_external_cancel_drains_workers() -> None:
    started = asyncio.Event()
    worker_drained = False

    async def worker(_item: int) -> int:
        nonlocal worker_drained
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            worker_drained = True
            raise

    task = asyncio.create_task(run_bounded_stage([0, 1, 2], worker, concurrency=2))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert worker_drained is True


@pytest.mark.asyncio
async def test_run_bounded_stage_preserves_first_non_cancel_error_among_multiple() -> None:
    both_started = asyncio.Event()
    count = 0

    async def worker(item: int) -> int:
        nonlocal count
        count += 1
        if count == 2:
            both_started.set()
        await both_started.wait()
        if item == 0:
            raise RuntimeError("first-root-cause")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            raise RuntimeError("secondary-cleanup-error") from None

    with pytest.raises(RuntimeError, match="first-root-cause"):
        await run_bounded_stage([0, 1, 2], worker, concurrency=2)


def test_primary_exception_unwraps_nested_exception_group() -> None:
    root = RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED")
    secondary = ValueError("secondary")
    nested = BaseExceptionGroup(
        "outer",
        [
            asyncio.CancelledError(),
            ExceptionGroup("inner", [root, secondary]),
        ],
    )

    assert primary_exception(nested) is root
    assert classify_error(nested) is ErrorCode.RATE_LIMIT


def test_primary_exception_falls_back_to_first_cancel_when_only_cancels() -> None:
    c1 = asyncio.CancelledError("c1")
    c2 = asyncio.CancelledError("c2")
    group = BaseExceptionGroup("only-cancels", [c1, c2])

    assert primary_exception(group) is c1
