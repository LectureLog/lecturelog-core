from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from typing import Any

from lecturelog.application.worker import safe_task_dir
from lecturelog.domain.durable_inputs import task_artifacts_prefix
from lecturelog.domain.ports import Storage, TaskRepository

logger = logging.getLogger(__name__)


class DeleteTaskUseCase:
    """Идемпотентное удаление задачи: отзыв владения, отмена работы, очистка scratch/MinIO и БД.

    Платформа ретраит DELETE при обрыве, поэтому повтор на уже удалённую
    задачу обязан завершаться успешно (никаких 404/500). Все шаги — no-op
    при отсутствии данных. При частичном сбое очистки MinIO tombstone-строка
    в БД сохраняется (с отозванным владением и сохранённым source_key), чтобы
    повторный DELETE безопасно дочистил оставшиеся префиксы.
    """

    def __init__(
        self,
        repository: TaskRepository,
        storage: Storage,
        cancel_running: Callable[[str], Awaitable[Any]] | None = None,
        work_dir: Path | None = None,
    ):
        self._repo = repository
        self._storage = storage
        self._cancel_running = cancel_running
        self._work_dir = work_dir

    async def execute(self, task_id: str) -> None:
        # Шаг 1: атомарно отзываем право владения (tombstone deleted_at + инкремент lease_token),
        # чтобы ни текущий, ни сторонний воркер не могли продолжить запись или подобрать задачу.
        # Повторный вызов после частичного сбоя по-прежнему возвращает строку и её source_key.
        if hasattr(self._repo, "mark_deleting"):
            task = await self._repo.mark_deleting(task_id)
        else:
            task = await self._repo.get(task_id)

        # Шаг 2: останавливаем и дреним активную работу этой задачи в локальном воркере.
        if self._cancel_running is not None:
            await self._cancel_running(task_id)

        # Шаг 3: best-effort удаляем локальный scratch задачи (только безопасный прямой потомок).
        if self._work_dir is not None:
            task_dir = self._work_dir / task_id
            if safe_task_dir(task_dir, self._work_dir):
                try:
                    await asyncio.to_thread(shutil.rmtree, task_dir)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning(
                        "DELETE: не удалось очистить локальный work_dir task=%s: %s",
                        task_id,
                        exc,
                    )

        # Шаг 4: чистим все префиксы задачи в MinIO; при частичном сбое доочищаем
        # остальные префиксы, затем пробрасываем первую ошибку БЕЗ удаления tombstone-строки.
        prefixes = [
            f"results/{task_id}/",
            f"results-tmp/{task_id}/",
            task_artifacts_prefix(task_id),
        ]
        if task is not None and task.source_key:
            source_path = PurePosixPath(task.source_key)
            parts = source_path.parts
            if (
                len(parts) >= 3
                and parts[0] == "uploads"
                and ".." not in parts
                and parts[1] not in ("", ".", "..")
            ):
                prefixes.append(f"{source_path.parent}/")

        first_error: Exception | None = None
        for prefix in prefixes:
            try:
                await self._storage.delete_prefix(prefix)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "DELETE: сбой очистки префикса %s для task=%s: %s",
                    prefix,
                    task_id,
                    exc,
                )
                if first_error is None:
                    first_error = exc

        if first_error is not None:
            raise first_error

        # Шаг 5: окончательно удаляем строку только после полной очистки хранилища.
        await self._repo.delete(task_id)
