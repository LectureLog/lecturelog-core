from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import socket
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from lecturelog.domain.durable_inputs import task_artifacts_prefix
from lecturelog.domain.enums import ErrorCode, TaskStatus
from lecturelog.domain.exceptions import InputIntegrityError, TaskOwnershipLost
from lecturelog.domain.media_source import MediaSource
from lecturelog.domain.models import Task, TaskLease
from lecturelog.domain.ports import SlideProvider, Storage, TaskRepository

logger = logging.getLogger(__name__)

_TASK_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
# Запись кеша транскриптов: каталог с именем-хешем sha256.
_CACHE_ENTRY_RE = re.compile(r"[0-9a-f]{64}\Z")

# Служебный marker терминального состояния внутри workspace задачи: TTL считается по нему,
# а не по mtime медиафайлов. Каталоги-соседи задач (results_tmp, кеш транскриптов) sweeper
# не трогает: кеш обязан пережить workspace упавшей задачи, иначе перезапуск заплатит за STT.
TERMINAL_MARKER = ".terminal.json"
RESERVED_DIRS = frozenset({"results_tmp", "transcript_cache"})

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _is_task_id(name: str) -> bool:
    """Имя - task_id (32 hex): единственная проверка для cleanup воркера и sweeper."""
    return _TASK_ID_RE.fullmatch(name) is not None


def _safe_task_dir(path: Path, work_root: Path) -> bool:
    """Каталог задачи: имя - task_id, не symlink, прямой потомок work_root."""
    if not _is_task_id(path.name) or path.is_symlink():
        return False
    return path.resolve().parent == work_root.resolve()


def write_terminal_marker(work_dir: Path, status: TaskStatus, clock: Clock = utc_now) -> None:
    """Атомарно записать marker (статус и UTC-время). Best-effort, без текста ошибки."""
    payload = json.dumps({"status": status.value, "at": clock().astimezone(UTC).isoformat()})
    tmp = work_dir / (TERMINAL_MARKER + ".tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, work_dir / TERMINAL_MARKER)
    except OSError as exc:
        logger.warning("Воркер: не записан marker work_dir=%s: %s", work_dir, exc)


def _read_terminal_time(work_dir: Path) -> datetime | None:
    try:
        raw = json.loads((work_dir / TERMINAL_MARKER).read_text(encoding="utf-8"))
        at = datetime.fromisoformat(raw["at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _has_active_lease(task: Task, now: datetime) -> bool:
    expires = getattr(task, "lease_expires_at", None)
    owner = getattr(task, "owner_id", None)
    if not owner or expires is None:
        return False
    return _as_utc(expires) > _as_utc(now)


@dataclass
class SweepResult:
    scanned: int = 0
    deleted: int = 0
    skipped: int = 0
    cache_deleted: int = 0
    artifacts_deleted: int = 0


class WorkDirSweeper:
    """Страховочная TTL-очистка workspace упавших задач и промежуточных артефактов в хранилище.

    Локально удаляет только каталоги задач в статусе FAILED, чей marker старше срока хранения.
    PENDING/PROCESSING/DONE/INTERRUPTED, активные аренды и каталоги без строки в БД не трогает.

    Если задан `storage`, дополнительно чистит промежуточные артефакты `tasks/<task_id>/`:
    - после подтверждённого экспорта (`DONE` и наличие объектов в `results/<task_id>/`);
    - после истечения `failed_retention` для `FAILED`-задач.
    Активные задачи, активные аренды, незавершённый приём (без строки в БД) и другие задачи
    с похожими входами строго защищены границей `task_id`.
    """

    def __init__(
        self,
        repository: TaskRepository,
        work_root: Path,
        failed_retention: timedelta,
        clock: Clock = utc_now,
        *,
        transcript_cache_dir: Path | None = None,
        cache_retention: timedelta | None = None,
        storage: Storage | None = None,
    ):
        self._repo = repository
        self._root = work_root
        self._retention = failed_retention
        self._clock = clock
        self._cache_dir = transcript_cache_dir
        self._cache_retention = cache_retention
        self._storage = storage
        self._lock = asyncio.Lock()

    async def sweep(self) -> SweepResult:
        result = SweepResult()
        if self._lock.locked():  # параллельные проходы запрещены
            return result
        async with self._lock:
            try:
                entries = await asyncio.to_thread(lambda: sorted(self._root.iterdir()))
            except OSError as exc:
                logger.warning("Sweeper: не прочитан WORK_DIR %s: %s", self._root, exc)
                entries = []
            for entry in entries:
                if entry.name in RESERVED_DIRS:
                    continue
                result.scanned += 1
                try:
                    deleted = await self._sweep_one(entry)
                except Exception as exc:  # ошибка одного каталога не останавливает проход
                    logger.warning("Sweeper: сбой на %s: %s", entry, exc)
                    deleted = False
                if deleted:
                    result.deleted += 1
                else:
                    result.skipped += 1
            result.cache_deleted = await self._sweep_cache()
            result.artifacts_deleted = await self._sweep_storage_artifacts()
        logger.info(
            "Sweeper: scanned=%d deleted=%d skipped=%d cache_deleted=%d artifacts_deleted=%d",
            result.scanned,
            result.deleted,
            result.skipped,
            result.cache_deleted,
            result.artifacts_deleted,
        )
        return result

    async def _sweep_cache(self) -> int:
        """Удалить записи кеша транскриптов старше срока; сбой записи проход не прерывает."""
        if self._cache_dir is None or self._cache_retention is None:
            return 0
        try:
            entries = await asyncio.to_thread(lambda: sorted(self._cache_dir.iterdir()))
        except OSError as exc:
            if not isinstance(exc, FileNotFoundError):
                logger.warning("Sweeper: не прочитан кеш транскриптов %s: %s", self._cache_dir, exc)
            return 0
        now = self._clock()
        deleted = 0
        for entry in entries:
            try:
                if (
                    not _CACHE_ENTRY_RE.fullmatch(entry.name)
                    or entry.is_symlink()
                    or not entry.is_dir()
                ):
                    continue
                used_at = datetime.fromtimestamp(entry.stat().st_mtime, UTC)
                if now - used_at < self._cache_retention:
                    continue
                await asyncio.to_thread(shutil.rmtree, entry)
                logger.info("Sweeper: удалена устаревшая запись кеша транскриптов %s", entry.name)
                deleted += 1
            except Exception as exc:  # ошибка одной записи не останавливает проход
                logger.warning("Sweeper: сбой на записи кеша %s: %s", entry, exc)
        return deleted

    async def _sweep_storage_artifacts(self) -> int:
        """Очистить промежуточные объекты tasks/<task_id>/ по политике хранения."""
        if self._storage is None:
            return 0
        try:
            keys = await self._storage.list_keys("tasks/")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sweeper: не прочитан префикс tasks/ в хранилище: %s", exc)
            return 0

        task_ids: set[str] = set()
        for key in keys:
            parts = key.split("/", 2)
            if len(parts) >= 2 and parts[0] == "tasks" and _is_task_id(parts[1]):
                task_ids.add(parts[1])

        now = _as_utc(self._clock())
        deleted = 0
        for task_id in sorted(task_ids):
            try:
                task = await self._repo.get(task_id)
                if task is None:
                    # Может быть в процессе приёма (POST /tasks ещё не записал строку БД).
                    continue
                if task.status in (TaskStatus.PENDING, TaskStatus.PROCESSING) or _has_active_lease(
                    task, now
                ):
                    continue
                if task.status == TaskStatus.DONE:
                    expected_prefix = f"results/{task_id}/"
                    if task.result_path != expected_prefix:
                        continue
                    exported_keys = await self._storage.list_keys(expected_prefix)
                    if not exported_keys:
                        continue
                    await self._storage.delete_prefix(task_artifacts_prefix(task_id))
                    logger.info(
                        "Sweeper: очищены промежуточные артефакты завершённой задачи task=%s",
                        task_id,
                    )
                    deleted += 1
                elif task.status == TaskStatus.FAILED:
                    updated_at = _as_utc(task.updated_at)
                    if now - updated_at < self._retention:
                        continue
                    await self._storage.delete_prefix(task_artifacts_prefix(task_id))
                    logger.info(
                        "Sweeper: очищены просроченные артефакты упавшей задачи task=%s",
                        task_id,
                    )
                    deleted += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Sweeper: сбой очистки артефактов task=%s: %s", task_id, exc)
        return deleted

    async def _sweep_one(self, entry: Path) -> bool:
        if not _safe_task_dir(entry, self._root):
            return False
        task = await self._repo.get(entry.name)
        now = _as_utc(self._clock())
        if task is None or task.status != TaskStatus.FAILED or _has_active_lease(task, now):
            return False
        at = _read_terminal_time(entry)
        if at is not None and at > now:
            logger.warning("Sweeper: marker из будущего, откат на mtime task=%s", entry.name)
            at = None
        if at is None:
            # Marker нет/битый/из будущего: считаем от mtime каталога.
            at = datetime.fromtimestamp(entry.stat().st_mtime, UTC)
        if now - at < self._retention:
            return False
        await asyncio.to_thread(shutil.rmtree, entry)
        logger.info("Sweeper: удалён workspace упавшей задачи task=%s", entry.name)
        return True


@dataclass
class PipelineJob:
    task_id: str
    task: Task
    source: MediaSource
    slide_provider: SlideProvider | None
    work_dir: Path
    # Отложенный видео-провайдер: строится после transcribe из (video_path, srt_path) —
    # стадии кадров нужен транскрипт (оракул live-coding, легенда QC).
    video_slide_provider_factory: Callable[[Path, Path], SlideProvider] | None = None
    # Заранее захваченная аренда (при подборе через recover_once); для прямого enqueue — None.
    lease: TaskLease | None = None


class PipelineWorker:
    def __init__(
        self,
        service,
        concurrency: int,
        clock: Clock = utc_now,
        *,
        repository: TaskRepository | None = None,
        storage: Storage | None = None,
        work_dir: Path | None = None,
        frames_provider_factory: Callable[[Path, Path], SlideProvider] | None = None,
        owner_id: str | None = None,
        lease_duration: timedelta = timedelta(seconds=60),
        heartbeat_interval: timedelta = timedelta(seconds=20),
        recovery_poll_interval: timedelta | None = None,
        task_deadline: timedelta | None = timedelta(hours=48),
    ):
        self._service = service
        self._clock = clock
        self._concurrency = concurrency
        self._repo = repository
        self._storage = storage
        self._work_dir = work_dir
        self._frames_provider_factory = frames_provider_factory
        self._owner_id = owner_id or f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"
        self._lease_duration = lease_duration
        self._heartbeat_interval = heartbeat_interval
        self._recovery_poll_interval = recovery_poll_interval
        self._task_deadline = task_deadline
        self._queue: asyncio.Queue[PipelineJob] = asyncio.Queue()
        self._consumers: list[asyncio.Task] = []
        self._recovery_task: asyncio.Task | None = None
        self._active_jobs: dict[str, asyncio.Task[str]] = {}
        self._cancelled_ids: set[str] = set()

    @property
    def owner_id(self) -> str:
        return self._owner_id

    async def start(self) -> None:
        self._consumers = [asyncio.create_task(self._consume()) for _ in range(self._concurrency)]
        if (
            self._recovery_poll_interval is not None
            and self._repo is not None
            and self._storage is not None
            and self._work_dir is not None
        ):
            self._recovery_task = asyncio.create_task(self._recovery_loop())

    async def enqueue(self, job: PipelineJob) -> None:
        self._cancelled_ids.discard(job.task_id)
        await self._queue.put(job)

    async def cancel(self, task_id: str) -> bool:
        """Отменить активную или стоящую в очереди задачу и дождаться полного дренажа."""
        self._cancelled_ids.add(task_id)
        job_task = self._active_jobs.get(task_id)
        if job_task is None:
            return False
        if not job_task.done():
            job_task.cancel()
        await asyncio.gather(job_task, return_exceptions=True)
        return True

    async def _recovery_loop(self) -> None:
        interval = (
            self._recovery_poll_interval.total_seconds()
            if self._recovery_poll_interval is not None
            else 5.0
        )
        while True:
            try:
                await self.recover_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Воркер %s: ошибка цикла подбора задач", self._owner_id)
            await asyncio.sleep(interval)

    async def recover_once(self) -> int:
        """Подобрать свободные/просроченные восстановимые задачи по числу свободных слотов."""
        if (
            self._repo is None
            or self._storage is None
            or self._work_dir is None
            or not hasattr(self._repo, "claim_next_recoverable")
        ):
            return 0

        from lecturelog.application.durable_inputs import TaskInputStore

        free_slots = self._concurrency - len(self._active_jobs) - self._queue.qsize()
        if free_slots <= 0:
            return 0

        store = TaskInputStore(self._storage)
        recovered = 0
        for _ in range(free_slots):
            now = _as_utc(self._clock())
            claimed = await self._repo.claim_next_recoverable(
                owner_id=self._owner_id,
                lease_duration=self._lease_duration,
                now=now,
                default_deadline=self._task_deadline,
            )
            if claimed is None:
                break
            lease = self._lease_from_task(claimed, now)
            if lease.deadline_at is not None and now >= _as_utc(lease.deadline_at):
                await self._fail_expired_deadline(claimed, lease, now)
                continue
            try:
                restored = await store.restore_inputs(
                    claimed,
                    work_dir=self._work_dir,
                    frames_provider_factory=self._frames_provider_factory,
                )
            except InputIntegrityError as exc:
                logger.warning(
                    "Воркер %s: неустранимая ошибка восстановления task=%s: %s",
                    self._owner_id,
                    claimed.task_id,
                    exc,
                )
                await self._fail_unrecoverable_input(claimed, lease, str(exc), now)
                continue
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Воркер %s: временный сбой восстановления task=%s, освобождаем аренду: %s",
                    self._owner_id,
                    claimed.task_id,
                    exc,
                )
                if hasattr(self._repo, "release_lease"):
                    with contextlib.suppress(Exception):
                        await self._repo.release_lease(
                            claimed.task_id,
                            owner_id=lease.owner_id,
                            lease_token=lease.lease_token,
                            now=_as_utc(self._clock()),
                        )
                continue

            if claimed.task_id in self._cancelled_ids:
                self._cancelled_ids.discard(claimed.task_id)
                shutil.rmtree(restored.work_dir, ignore_errors=True)
                continue

            job = restored.to_pipeline_job()
            job.lease = lease
            await self.enqueue(job)
            recovered += 1
        return recovered

    def _lease_from_task(self, task: Task, fallback_now: datetime) -> TaskLease:
        return TaskLease(
            task_id=task.task_id,
            owner_id=task.owner_id or self._owner_id,
            lease_token=task.lease_token,
            lease_expires_at=task.lease_expires_at or (fallback_now + self._lease_duration),
            attempt_count=task.attempt_count,
            deadline_at=task.deadline_at,
        )

    async def _fail_expired_deadline(self, task: Task, lease: TaskLease, now: datetime) -> None:
        if self._repo is None or not hasattr(self._repo, "update_fenced"):
            return
        task.status = TaskStatus.FAILED
        task.error = "Срок жизни задачи истёк"
        task.error_code = ErrorCode.INTERNAL
        await self._repo.update_fenced(
            task,
            owner_id=lease.owner_id,
            lease_token=lease.lease_token,
            now=now,
        )

    async def _fail_unrecoverable_input(
        self, task: Task, lease: TaskLease, detail: str, now: datetime
    ) -> None:
        if self._repo is None or not hasattr(self._repo, "update_fenced"):
            return
        task.status = TaskStatus.FAILED
        task.error = detail
        task.error_code = ErrorCode.INTERNAL
        await self._repo.update_fenced(
            task,
            owner_id=lease.owner_id,
            lease_token=lease.lease_token,
            now=now,
        )

    async def _heartbeat_loop(
        self,
        lease: TaskLease,
        job_task: asyncio.Task[str],
        ownership_lost: asyncio.Event,
    ) -> None:
        if self._repo is None or not hasattr(self._repo, "renew_lease"):
            return
        interval = self._heartbeat_interval.total_seconds()
        expires_at = _as_utc(lease.lease_expires_at)
        while not job_task.done():
            await asyncio.sleep(interval)
            if job_task.done():
                break
            now = _as_utc(self._clock())
            try:
                renewed = await self._repo.renew_lease(
                    lease.task_id,
                    lease.owner_id,
                    lease.lease_token,
                    self._lease_duration,
                    now=now,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Воркер %s: сбой продления аренды task=%s: %s",
                    self._owner_id,
                    lease.task_id,
                    exc,
                )
                if now >= expires_at:
                    ownership_lost.set()
                    if not job_task.done():
                        job_task.cancel()
                    return
                continue

            if renewed is None:
                logger.warning(
                    "Воркер %s: утрачено владение task=%s (token=%d), отменяем выполнение",
                    self._owner_id,
                    lease.task_id,
                    lease.lease_token,
                )
                ownership_lost.set()
                if not job_task.done():
                    job_task.cancel()
                return
            expires_at = _as_utc(renewed)

    async def _cleanup_after_deleted_ownership_loss(self, job: PipelineJob) -> None:
        """Если владение утрачено из-за DELETE, убрать локальный scratch и случайные объекты."""
        if self._repo is None:
            return
        try:
            existing = await self._repo.get(job.task_id)
        except Exception:  # noqa: BLE001
            return
        if existing is not None:
            # Задачу перехватил другой владелец — его объекты не трогаем.
            return
        if self._storage is not None and _is_task_id(job.task_id):
            with contextlib.suppress(Exception):
                await self._storage.delete_prefix(f"results/{job.task_id}/")
            with contextlib.suppress(Exception):
                await self._storage.delete_prefix(task_artifacts_prefix(job.task_id))
        if (
            _is_task_id(job.task_id)
            and job.work_dir.name == job.task_id
            and not job.work_dir.is_symlink()
        ):
            with contextlib.suppress(OSError):
                await asyncio.to_thread(shutil.rmtree, job.work_dir, True)

    async def _cleanup_completed_work_dir(self, job: PipelineJob, result_path: str) -> None:
        """Best-effort удалить scratch и промежуточные артефакты после подтверждённого экспорта."""
        expected_prefix = f"results/{job.task_id}/"
        if result_path != expected_prefix:
            return

        # Промежуточные материалы в MinIO (tasks/<task_id>/) чистим только после
        # подтверждения наличия результата в results/<task_id>/ и статуса DONE.
        if self._storage is not None and _is_task_id(job.task_id):
            try:
                confirmed = True
                if self._repo is not None:
                    persisted = await self._repo.get(job.task_id)
                    confirmed = (
                        persisted is not None
                        and persisted.status == TaskStatus.DONE
                        and persisted.result_path == expected_prefix
                    )
                if confirmed and await self._storage.list_keys(expected_prefix):
                    await self._storage.delete_prefix(task_artifacts_prefix(job.task_id))
                    logger.info(
                        "Воркер: очищены промежуточные артефакты завершённой задачи task=%s",
                        job.task_id,
                    )
            except Exception as exc:  # noqa: BLE001 — cleanup не должен менять DONE на FAILED
                logger.warning(
                    "Воркер: не удалось очистить tasks/%s/ после экспорта: %s",
                    job.task_id,
                    exc,
                )

        if not _is_task_id(job.task_id) or job.work_dir.name != job.task_id:
            logger.error(
                "Воркер: небезопасный work_dir для cleanup task=%s path=%s",
                job.task_id,
                job.work_dir,
            )
            return
        if job.work_dir.is_symlink():
            logger.error("Воркер: symlink work_dir не удалён task=%s", job.task_id)
            return

        try:
            await asyncio.to_thread(shutil.rmtree, job.work_dir)
        except FileNotFoundError:
            return
        except OSError as exc:
            # Cleanup не должен менять уже сохранённую DONE-задачу на FAILED.
            logger.warning(
                "Воркер: не удалось очистить work_dir task=%s path=%s: %s",
                job.task_id,
                job.work_dir,
                exc,
            )
        else:
            logger.info("Воркер: очищен work_dir завершённой задачи task=%s", job.task_id)

    async def _consume(self) -> None:
        while True:
            job = await self._queue.get()
            heartbeat_task: asyncio.Task[None] | None = None
            lease: TaskLease | None = job.lease
            ownership_lost = asyncio.Event()
            try:
                if job.task_id in self._cancelled_ids:
                    self._cancelled_ids.discard(job.task_id)
                    logger.info("Воркер: задача %s отменена до старта, пропускаем", job.task_id)
                    continue

                if lease is None and self._repo is not None and hasattr(self._repo, "try_claim"):
                    now = _as_utc(self._clock())
                    claimed = await self._repo.try_claim(
                        job.task_id,
                        owner_id=self._owner_id,
                        lease_duration=self._lease_duration,
                        now=now,
                        default_deadline=self._task_deadline,
                    )
                    if claimed is None:
                        logger.info(
                            "Воркер %s: задача %s уже занята, удалена или завершена — пропускаем",
                            self._owner_id,
                            job.task_id,
                        )
                        continue
                    job.task = claimed
                    lease = self._lease_from_task(claimed, now)

                if lease is not None and lease.deadline_at is not None:
                    now = _as_utc(self._clock())
                    if now >= _as_utc(lease.deadline_at):
                        await self._fail_expired_deadline(job.task, lease, now)
                        continue

                run_kwargs: dict[str, object] = {
                    "task": job.task,
                    "source": job.source,
                    "slide_provider": job.slide_provider,
                    "work_dir": job.work_dir,
                    "video_slide_provider_factory": job.video_slide_provider_factory,
                }
                if lease is not None:
                    run_kwargs["lease"] = lease

                job_task: asyncio.Task[str] = asyncio.create_task(self._service.run(**run_kwargs))
                self._active_jobs[job.task_id] = job_task
                if lease is not None:
                    heartbeat_task = asyncio.create_task(
                        self._heartbeat_loop(lease, job_task, ownership_lost)
                    )
                try:
                    result_path = await job_task
                except TaskOwnershipLost:
                    logger.warning(
                        "Воркер %s: задача %s прервана из-за утраты владения",
                        self._owner_id,
                        job.task_id,
                    )
                    continue
                except asyncio.CancelledError:
                    if not job_task.done():
                        job_task.cancel()
                        await asyncio.gather(job_task, return_exceptions=True)
                    current = asyncio.current_task()
                    consumer_cancelled = current is not None and current.cancelling() > 0
                    if not consumer_cancelled and ownership_lost.is_set():
                        logger.warning(
                            "Воркер %s: задача %s отменена heartbeat-ом после утраты владения",
                            self._owner_id,
                            job.task_id,
                        )
                        await self._cleanup_after_deleted_ownership_loss(job)
                        continue
                    if not consumer_cancelled and job.task_id in self._cancelled_ids:
                        self._cancelled_ids.discard(job.task_id)
                        logger.info("Воркер: задача %s отменена и сдренирована", job.task_id)
                        continue
                    if (
                        lease is not None
                        and self._repo is not None
                        and hasattr(self._repo, "release_lease")
                    ):
                        with contextlib.suppress(Exception):
                            await self._repo.release_lease(
                                lease.task_id,
                                owner_id=lease.owner_id,
                                lease_token=lease.lease_token,
                                now=_as_utc(self._clock()),
                            )
                    raise
                finally:
                    if heartbeat_task is not None:
                        heartbeat_task.cancel()
                        await asyncio.gather(heartbeat_task, return_exceptions=True)
                    self._active_jobs.pop(job.task_id, None)
                await self._cleanup_completed_work_dir(job, result_path)
            except Exception as exc:  # задача уже помечена FAILED в repo
                logger.warning("Воркер: задача %s завершилась ошибкой: %s", job.task_id, exc)
                if job.work_dir.is_dir() and _safe_task_dir(job.work_dir, job.work_dir.parent):
                    await asyncio.to_thread(
                        write_terminal_marker, job.work_dir, TaskStatus.FAILED, self._clock
                    )
            finally:
                self._queue.task_done()

    async def stop(self, *, cancel_active: bool = False) -> None:
        if self._recovery_task is not None:
            self._recovery_task.cancel()
            await asyncio.gather(self._recovery_task, return_exceptions=True)
            self._recovery_task = None
        if cancel_active:
            for job_task in list(self._active_jobs.values()):
                if not job_task.done():
                    job_task.cancel()
        else:
            await self._queue.join()  # дождаться обработки всех заданий
        for c in self._consumers:
            c.cancel()
        await asyncio.gather(*self._consumers, return_exceptions=True)
        self._consumers = []
