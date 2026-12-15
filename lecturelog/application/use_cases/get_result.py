from __future__ import annotations

from lecturelog.domain.enums import TaskStatus
from lecturelog.domain.exceptions import ResultNotReady, TaskNotFound
from lecturelog.domain.ports import TaskRepository


class GetResultUseCase:
    def __init__(self, repository: TaskRepository):
        self._repo = repository

    async def execute(self, task_id: str) -> str:
        # Возвращает ПРЕФИКС папки результата только для DONE-задачи. Листинг объектов,
        # сборку zip на лету и presigned делает слой API через порт Storage.
        task = await self._repo.get(task_id)
        if task is None:
            raise TaskNotFound(task_id)
        if task.status != TaskStatus.DONE or not task.result_path:
            raise ResultNotReady(task_id)
        return task.result_path
