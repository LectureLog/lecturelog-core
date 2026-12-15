from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from typing import cast

from lecturelog.application.error_classifier import primary_exception


async def _drain_tasks(tasks: list[asyncio.Task[None]]) -> None:
    """Дождаться полного завершения всех дочерних задач и собрать их исключения.

    Устойчив к повторному CancelledError во время дренажа: все задачи
    гарантированно завершаются до возврата, исключения не остаются
    невостребованными.
    """
    pending_cancel: asyncio.CancelledError | None = None
    while True:
        alive = [t for t in tasks if not t.done()]
        if not alive:
            break
        try:
            await asyncio.gather(*alive, return_exceptions=True)
        except asyncio.CancelledError as exc:
            pending_cancel = exc
            for t in alive:
                if not t.done():
                    t.cancel()
    # Собрать исключения уже завершившихся задач (на случай если какая-то упала
    # до входа в gather), чтобы asyncio не логировал "Task exception was never retrieved".
    for t in tasks:
        if t.done() and not t.cancelled():
            t.exception()
    if pending_cancel is not None:
        raise pending_cancel


async def run_bounded_stage[T, R](
    items: Sequence[T],
    worker_fn: Callable[[T], Awaitable[R]],
    *,
    concurrency: int,
    on_item_done: Callable[[T, R], Awaitable[None]] | None = None,
) -> list[R]:
    """Выполнить стадию ограниченным пулом воркеров с fail-fast остановкой и дренажем.

    Запускает ровно ``min(max(1, concurrency), len(items))`` воркеров, каждый из которых
    тянет следующий элемент по мере готовности, пока стадия не остановлена.

    При первой фатальной ошибке в ``worker_fn`` или ``on_item_done``, а также при внешней
    отмене:
    - выдача новых элементов немедленно прекращается;
    - все остальные активные воркеры отменяются;
    - выполняется полный дренаж всех дочерних задач с сбором их исключений;
    - сохраняется и пробрасывается исходная причина ошибки (развёрнутая через
      ``primary_exception``), либо ``asyncio.CancelledError`` при внешней отмене.
    """
    total = len(items)
    if total == 0:
        return []

    worker_count = min(max(1, concurrency), total)
    results: list[R | None] = [None] * total
    next_index = 0
    stopped = False
    primary_error: BaseException | None = None
    workers: list[asyncio.Task[None]] = []

    def _stop_and_cancel_others(current: asyncio.Task[None] | None) -> None:
        nonlocal stopped
        stopped = True
        for w in workers:
            if w is not current and not w.done():
                w.cancel()

    async def _worker() -> None:
        nonlocal next_index, primary_error
        current = asyncio.current_task()
        while not stopped:
            if next_index >= total:
                return
            idx = next_index
            next_index += 1
            item = items[idx]
            try:
                res = await worker_fn(item)
                if stopped:
                    return
                results[idx] = res
                if on_item_done is not None:
                    await on_item_done(item, res)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if primary_error is None:
                    primary_error = primary_exception(exc)
                _stop_and_cancel_others(current)
                return

    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]

    try:
        await asyncio.gather(*workers, return_exceptions=True)
    except asyncio.CancelledError:
        _stop_and_cancel_others(None)
        with contextlib.suppress(asyncio.CancelledError):
            await _drain_tasks(workers)
        raise
    else:
        await _drain_tasks(workers)

    if primary_error is not None:
        raise primary_error

    return cast(list[R], results)
